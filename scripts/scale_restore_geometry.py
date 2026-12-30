"""Rebuild missing HM3D training navigation surfaces, without modifying source meshes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np

from scale_view_sample import viewpoints


def build(mesh, output, settings):
    import habitat_sim as hs
    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = str(mesh.resolve())
    cfg.load_semantic_mesh = False
    cfg.enable_physics = False
    cfg.create_renderer = False
    sim = hs.Simulator(hs.Configuration(cfg, [hs.agent.AgentConfiguration()]))
    try:
        if not sim.recompute_navmesh(sim.pathfinder, settings):
            raise ValueError("Cannot reconstruct surface")
        if not sim.pathfinder.save_nav_mesh(str(output)):
            raise ValueError("Mesh write failed")
    finally:
        sim.close()


def assess(mesh, points):
    import habitat_sim as hs
    pf = hs.PathFinder()
    if not pf.load_nav_mesh(str(mesh)):
        raise ValueError("Unreadable mesh")
    d = np.linalg.norm(np.array([pf.snap_point(p) for p in points])-points, axis=1)
    mask = np.isfinite(d) & (d <= .2)
    return dict(total=len(d), attached=int(mask.sum()), area=pf.navigable_area, islands=pf.num_islands)


def fetch(repo, rev, record, root):
    path = record["path"]
    subprocess.run(["hf", "download", repo, path, "--type", "dataset", "--revision", rev,
                    "--local-dir", str(root), "--max-workers", "1", "--format", "quiet"],
                   check=True, stdout=subprocess.DEVNULL)
    mesh = root/path
    if sha256(mesh.read_bytes()).hexdigest() != record["lfs"]["sha256"]:
        raise ValueError("Texture checksum mismatch")
    return mesh


def restore(nav, pilot, metadata, assets, archive, work):
    import habitat_sim as hs
    existing = {p.parent.name: p for p in nav.glob("*/*.basis.navmesh")}
    added = {p.parent.name: p for p in assets.glob("*/*.basis.navmesh")}
    src = json.loads((metadata/"bingCS.json").read_text())
    rev = json.loads((metadata/"bingCS-info.json").read_text())["sha"]
    textures = {k["path"].split("/")[1]: k for k in src
                if k["path"].startswith("train/") and k["path"].endswith(".basis.glb")}
    labels = {k["path"].split("/")[1] for k in src
              if k["path"].startswith("train/") and k["path"].endswith(".semantic.glb")}
    available = {**existing, **added}
    pending = set(textures)-set(available)
    if len(textures) != 800 or not set(available) <= textures.keys():
        raise ValueError("Unexpected training buildings")
    pf = hs.PathFinder()
    if not pf.load_nav_mesh(str(existing[min(existing)])):
        raise ValueError("Missing reference surface settings")
    results = {}
    with ZipFile(archive) as z:
        def points(key):
            name = f"r2r_preprocess_data/connectivity/{key}_connectivity.json"
            rows = json.loads(z.read(name))
            return viewpoints(rows, len(rows))

        # Independently reconstruct a known mesh before generating any missing one.
        for rec in json.loads((pilot/"manifest.json").read_text())[:2]:
            key = rec["k"]
            p = points(key)
            m = work/(key+".test.navmesh")
            build(pilot/"assets"/rec["file"], m, pf.nav_mesh_settings)
            a, b = assess(existing[key], p), assess(m, p)
            print("reconstruction check", key, a, b, flush=True)
            if b["attached"] < .97*a["attached"] or abs(b["area"]/a["area"]-1) > .05:
                raise RuntimeError("Reference scene cannot be reproduced")
        for key in sorted(textures, key=lambda k: (k not in labels, k not in pending, k)):
            if (work/"user-paused.json").exists():
                raise RuntimeError("Paused")
            target = work/"train"/key/(key[6:]+".basis.navmesh")
            target.parent.mkdir(exist_ok=True, parents=True)
            if key in pending:
                if not target.exists():
                    with tempfile.TemporaryDirectory(dir=work) as folder:
                        model = fetch("bingCS/hm3d", rev, textures[key], Path(folder))
                        tmp = Path(folder)/target.name
                        build(model, tmp, pf.nav_mesh_settings)
                        tmp.replace(target)
                source = "reconstructed"
            else:
                source = "original" if key in existing else "additional"
                if not target.exists():
                    shutil.copyfile(available[key], target)
            result = assess(target, points(key))
            results[key] = dict(**result, source=source, semantics=key in labels)
            (work/"geometry.json").write_text(json.dumps(results))
            if key in pending or len(results) % 50 == 0:
                print(len(results), key, source, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nav", "pilot", "metadata", "assets", "archive", "work"):
        parser.add_argument(name, type=Path)
    restore(**vars(parser.parse_args()))
