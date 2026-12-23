"""Rebuild static memories from a new official export, keeping the trained encoder fixed."""

from pathlib import Path

import torch

from ..static_map.common import file_info, load, save
from ..static_map.config import MEMORY
from ..static_map.data import KINDS, manifests
from ..static_map.dataset import check_graph, check_splits, file_version
from ..static_map.inference import open_encoder
from ..static_map.map_index import build_index, validate_index
from ..static_map.memory import load_memory
from ..static_map.views import inputs
from .config import config, parser, read, write


def encode_scene(reader, raw, texts, row, cache, version):
    ids = row["text_index"]
    vectors = cache["vectors"].index_select(0, ids).float()
    if not torch.isfinite(vectors).all() or not torch.allclose(
        vectors.norm(dim=1), torch.ones(len(ids)), atol=1e-5
    ):
        raise ValueError("Invalid map text vectors")
    memory = reader.encode_graph(
        raw,
        vectors,
        cache["metadata"],
        row["ids"],
        [texts[j] for j in ids.tolist()],
        version,
    )
    # Use exactly the normalization and train vocabulary of the supplied
    # checkpoint, never statistics from validation buildings.
    g = inputs(raw, reader.schema, vectors)
    index = build_index(g)
    validate_index(raw, index)
    if not torch.isfinite(memory["node_embeddings"]).all():
        raise ValueError("Nonfinite static node")
    portals = torch.where(raw["kind"] == KINDS.index("portal"))[0]
    if len(portals) and (
        (index["node_region_ptr"].diff()[portals] != 2).any()
        or (memory["node_embeddings"][portals].norm(dim=-1) == 0).any()
    ):
        raise ValueError("Portal without both incident rooms or encoded evidence")
    item = dict(scene=raw["source"]["scene"], ids=raw["ids"], inputs=g, index=index)
    return item, memory


def rebuild(c, source, device):
    folder = Path(c["data"]["memory_root"])
    root = folder.parent
    prepared = Path(c["data"]["map_text"])
    if source.resolve() == root.resolve():
        raise ValueError("Use a fresh destination for re-encoding")
    split, paths = manifests(Path(c["data"]["map_root"]))
    audit = read(prepared / "audit.json")
    check_splits(audit)
    if split != audit["splits"] or split != read(source / "split_manifest.json"):
        raise ValueError("Map and encoder splits differ")
    reader = open_encoder(source / "encoder_only.pt", device)
    if reader.cfg["architecture"]["memory_dim"] != c["model"]["hidden_dim"]:
        raise ValueError("Map and policy dimensions differ")
    index = load(prepared / "text_index.pt")
    cache = load(prepared / "neobert.pt")
    if set(index["rows"]) != paths.keys():
        raise ValueError("Missing map descriptions")
    folder.mkdir(parents=True, exist_ok=True)
    (root / "prepared").mkdir(exist_ok=True)
    (root / "export_manifest.json").unlink(missing_ok=True)
    files = {}
    for group, scenes in split.items():
        for scene in scenes:
            location = prepared / "graphs" / f"{scene}.pt"
            raw = load(location)
            path, revision = paths[scene]
            expected = dict(
                **file_info(path), revision=revision, scene=scene, split=group
            )
            if raw["source"] != expected:
                raise ValueError(f"Map graph is stale: {scene}")
            check_graph(raw, audit["maps"][scene])
            version = file_version(location)
            item, memory = encode_scene(
                reader, raw, index["texts"], index["rows"][scene], cache, version
            )
            save(root / "prepared" / location.name, item)
            save(folder / location.name, memory)
            load_memory(folder / location.name, dict(scene=scene, **reader.meta))
            files[scene] = dict(split=group, version=version, nodes=len(raw["ids"]))
            print("encoded", group, scene, len(raw["ids"]), flush=True)
    target = root / "encoder_only.pt"
    if target.is_symlink():
        target.unlink()
    if target.exists():
        raise FileExistsError(target)
    target.symlink_to((source / "encoder_only.pt").resolve(strict=True))
    write(root / "split_manifest.json", split)
    write(
        root / "export_manifest.json",
        dict(
            **reader.meta,
            memory_format=MEMORY,
            memory_dim=c["model"]["hidden_dim"],
            files=files,
        ),
    )


if __name__ == "__main__":
    p = parser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    rebuild(config(args.config), args.source, args.device)
