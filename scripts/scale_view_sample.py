"""Render independent RGB-D observations from ScaleVLN training viewpoints, without labels."""
import argparse
import json
from pathlib import Path
import shutil
import struct
from zipfile import ZipFile

import numpy as np


def check_texture(mesh, key, size):
    """Validate the assigned scene and the 12-byte GLB header before rendering."""
    if (mesh.parent.name != key or mesh.name != key[6:]+".basis.glb"
            or not mesh.is_file() or size < 12 or mesh.stat().st_size != size):
        raise ValueError("Unexpected scene texture")
    with mesh.open("rb") as stream:
        if stream.read(12) != struct.pack("<4sII", b"glTF", 2, size):
            raise ValueError("Invalid GLB header")


def viewpoints(rows, limit):
    positions = []
    for row in rows:
        if row["included"]:
            x, y, z = row["pose"][3:12:4]
            positions.append([x, z, -y])
    p = np.unique(np.asarray(positions, dtype=float), axis=0)
    if not len(p) or not np.isfinite(p).all() or limit < 1:
        raise ValueError("Missing training viewpoints")
    # Sample space uniformly without using route frequency or a target.
    selected = [int(np.argmin(np.linalg.norm(p-p.mean(0), axis=1)))]
    distance = np.full(len(p), np.inf)
    while len(selected) < min(limit, len(p)):
        distance = np.minimum(distance, np.linalg.norm(p-p[selected[-1]], axis=1))
        selected.append(int(np.argmax(distance)))
    return p[selected]


def render(mesh, points, dest, size):
    import habitat_sim as hs
    from habitat_sim.utils.common import quat_from_angle_axis, quat_to_coeffs
    import magnum as mn
    from PIL import Image

    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = str(mesh.resolve())
    cfg.enable_physics = False
    cfg.load_semantic_mesh = False
    agent = hs.agent.AgentConfiguration()
    sensors = []
    for name, mode in (("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH)):
        s = hs.CameraSensorSpec()
        s.uuid, s.sensor_type = name, mode
        s.sensor_subtype = hs.SensorSubType.PINHOLE
        s.hfov = mn.Deg(90)
        s.resolution = mn.Vector2i(size, size)
        s.position = mn.Vector3(0., 1.25, 0.)
        s.orientation = mn.Vector3(-.18, 0., 0.)
        sensors.append(s)
    agent.sensor_specifications = sensors
    sim = hs.Simulator(hs.Configuration(cfg, [agent]))
    out = []
    try:
        for i, point in enumerate(points):
            for j in range(4):
                prefix = f"{i:03d}-{j}"
                a = hs.AgentState()
                a.position = point
                a.rotation = quat_from_angle_axis(j*np.pi/2, np.array([0., 1., 0.]))
                sim.get_agent(0).set_state(a)
                data = sim.get_sensor_observations()
                state = sim.get_agent(0).get_state().sensor_states["depth"]
                d = data["depth"]
                valid = np.isfinite(d) & (d > .05) & (d < 50.)
                if valid.mean() < .2:
                    continue
                Image.fromarray(data["rgb"][:, :, :3]).save(dest/(prefix+".jpg"), quality=94)
                Image.fromarray(np.rint(np.where(valid, d, 0.) * 1000).astype(np.uint16)).save(
                    dest/(prefix+".png"), compress_level=1)
                out.append(dict(id=prefix, site=i, ground=point.tolist(), position=state.position.tolist(),
                                rotation_xyzw=quat_to_coeffs(state.rotation).tolist(),
                                cx=(size-1)/2, cy=(size-1)/2, fx=size/2, fy=size/2))
    finally:
        sim.close()
    return out


def build(source, archive, work, *, sites=16, size=384, surfaces=None):
    with ZipFile(archive) as z:
        for rec in json.loads((source/"manifest.json").read_text()):
            if (work/"user-paused.json").exists():
                raise RuntimeError("Paused")
            key = rec["k"]
            mesh = source/"assets"/rec["file"]
            check_texture(mesh, key, rec["bytes"])
            if shutil.disk_usage(work).free < 3*2**30:
                raise RuntimeError("Insufficient space alongside training")
            name = f"r2r_preprocess_data/connectivity/{key}_connectivity.json"
            rows = json.loads(z.read(name))
            if surfaces is not None:
                import habitat_sim as hs
                pf = hs.PathFinder()
                if not pf.load_nav_mesh(str(surfaces/key/(key[6:]+".basis.navmesh"))):
                    raise ValueError("Missing navigation surface")
                for row in rows:
                    x, y, z0 = row["pose"][3:12:4]
                    point = np.array([x, z0, -y])
                    if not np.linalg.norm(pf.snap_point(point)-point) <= .2:
                        row["included"] = False
            p = viewpoints(rows, sites)
            dest = work/key
            dest.mkdir(exist_ok=True)
            cameras = render(mesh, p, dest, size)
            if not cameras:
                raise RuntimeError("No valid observations")
            (dest/"cameras.json").write_text(json.dumps(cameras))
            print(key, len(p), len(cameras), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--sites", type=int, default=16)
    parser.add_argument("--surfaces", type=Path)
    build(**vars(parser.parse_args()))
