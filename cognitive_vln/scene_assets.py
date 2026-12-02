from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .io import digest, file_digest, read_json, relpath


INSTANCE_SUFFIX = ".scene_instance.json"


def scene_stem(name):
    return name.removesuffix(INSTANCE_SUFFIX) if name.endswith(INSTANCE_SUFFIX) else name.removesuffix(".glb")


@dataclass(frozen=True)
class SceneAssets:
    path: Path
    navmesh: Path
    dataset: Optional[Path] = None
    articulated: bool = False

    def identity(self):
        fingerprints = {"scene_asset_sha256": file_digest(self.path), "navmesh_sha256": file_digest(self.navmesh)}
        if self.dataset:
            root = self.dataset.parent
            files = [self.dataset]
            if self.articulated:
                for folder in ("configs", "stages", "objects", "urdf"):
                    files.extend(path for path in (root / folder).rglob("*") if path.is_file())
            dependencies = [(str(path.relative_to(root)), file_digest(path)) for path in sorted(files)]
            fingerprints["scene_dataset_sha256"] = digest(dependencies)
        return fingerprints


def resolve_scene_assets(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing scene asset: {path}")
    if not path.name.endswith(INSTANCE_SUFFIX):
        navmesh = path.with_suffix(".navmesh")
        if not navmesh.is_file():
            raise FileNotFoundError(f"missing scene navmesh: {navmesh}")
        dataset = path.parent.parent / "mp3d.scene_dataset_config.json"
        return SceneAssets(path, navmesh, dataset if dataset.is_file() else None)

    root = path.parents[2] if len(path.parents) >= 3 else None
    if root is None or path.parent != root / "configs" / "scenes":
        raise ValueError(f"scene instance must be under the dataset's configs/scenes directory: {path}")
    dataset = root / "replicaCAD.scene_dataset_config.json"
    if not dataset.is_file():
        raise FileNotFoundError(f"missing ReplicaCAD dataset configuration: {dataset}")
    navmeshes = read_json(dataset)["navmesh_instances"]
    key = read_json(path).get("navmesh_instance")
    # Some released apartment instance files refer to an absent empty-stage alias.
    mapped = navmeshes.get(key) or navmeshes.get(scene_stem(path.name))
    if not isinstance(mapped, str):
        raise ValueError(f"no official navmesh for scene instance: {path}")
    navmesh = relpath(root, mapped)
    if not navmesh.is_file():
        raise FileNotFoundError(f"missing ReplicaCAD navmesh: {navmesh}")
    return SceneAssets(path, navmesh, dataset, articulated=True)
