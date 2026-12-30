"""Render held-out HM3DSem instance IDs at previously saved RGB-D camera poses."""
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import habitat_sim as hs
from habitat_sim.utils.common import quat_from_angle_axis, quat_to_coeffs
import magnum as mn
import numpy as np
from PIL import Image


def render(folder, key, images, output, official):
    name = key[6:]
    cfg = hs.SimulatorConfiguration()
    cfg.scene_dataset_config_file = str(folder/"trial.scene_dataset_config.json")
    cfg.scene_id = str(folder/key/(name+".basis.glb"))
    cfg.enable_physics = False
    cfg.load_semantic_mesh = True
    spec = hs.CameraSensorSpec()
    spec.uuid, spec.sensor_type = "label", hs.SensorType.SEMANTIC
    spec.sensor_subtype = hs.SensorSubType.PINHOLE
    spec.hfov = mn.Deg(90)
    spec.resolution = mn.Vector2i(384, 384)
    spec.position = mn.Vector3(0., 1.25, 0.)
    spec.orientation = mn.Vector3(-.18, 0., 0.)
    agent = hs.agent.AgentConfiguration()
    agent.sensor_specifications = [spec]
    sim = hs.Simulator(hs.Configuration(cfg, [agent]))
    try:
        labels = json.loads((official/key/"map.json").read_text())["labels"]
        classes = {}
        for obj in sim.semantic_scene.objects:
            if obj is not None:
                classes[str(obj.semantic_id)] = obj.category.name()
        matched = sum(s in labels and tag == labels[s][0] for s, tag in classes.items())
        print("id check", key, matched, len(classes), len(labels), list(classes.items())[:3],
              list(labels.items())[:3], flush=True)
        if matched != len(labels):
            raise ValueError("Wrong mapping of visible instances")
        output.mkdir(exist_ok=True)
        foreground = 0
        for camera in json.loads((images/key/"cameras.json").read_text()):
            j = int(camera["id"].split("-")[-1])
            a = hs.AgentState()
            a.position = np.asarray(camera["ground"])
            a.rotation = quat_from_angle_axis(j*np.pi/2, np.array([0., 1., 0.]))
            sim.get_agent(0).set_state(a)
            sensor = sim.get_agent(0).get_state().sensor_states["label"]
            assert np.allclose(camera["position"], sensor.position)
            assert np.allclose(camera["rotation_xyzw"], quat_to_coeffs(sensor.rotation))
            mask = sim.get_sensor_observations()["label"]
            if mask.max() > 65535:
                raise ValueError("Instance overflow")
            foreground += int(np.count_nonzero(mask))
            Image.fromarray(mask.astype(np.uint16)).save(output/(camera["id"]+".png"), compress_level=1)
        print("foreground", key, foreground, flush=True)
        if foreground == 0:
            raise ValueError("Empty semantic render")
    finally:
        sim.close()


def generate(src, views, images, official, out):
    with tarfile.open(src/"hm3d-train-semantic-configs-v0.2.tar") as cfg:
        config = json.load(cfg.extractfile("hm3d_annotated_train_basis.scene_dataset_config.json"))
    with tarfile.open(src/"hm3d-train-semantic-annots-v0.2.tar","r:") as data:
        for r in json.loads((views/"manifest.json").read_text()):
            if not r["reference"]:
                continue
            if (out/"user-paused.json").exists():
                raise RuntimeError("Paused")
            key = r["k"]
            with tempfile.TemporaryDirectory(dir=out) as d:
                tmp = Path(d)
                folder = tmp/key
                folder.mkdir()
                config["stages"]["paths"][".glb"] = [key+"/*.basis.glb"]
                # This HM3DSem release uses COLOR_0 per vertex.
                config["stages"]["default_attributes"]["has_semantic_textures"] = False
                config["scene_instances"]["paths"][".json"] = []
                (tmp/"trial.scene_dataset_config.json").write_text(json.dumps(config))
                mesh = views/"assets"/r["file"]
                (folder/mesh.name).symlink_to(mesh.resolve())
                for ext in ("glb", "txt"):
                    path = key[6:]+".semantic."+ext
                    with data.extractfile(key+"/"+path) as f, (folder/path).open("wb") as dest:
                        shutil.copyfileobj(f, dest)
                render(tmp, key, images, out/key, official)


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))
