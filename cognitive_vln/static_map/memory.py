"""Standalone CPU reader. Does not import model, PyG, or text encoders."""

from dataclasses import dataclass
from pathlib import Path
import torch
from .common import load
from .data import KINDS, RELATIONS, FIELDS, EDGE_FIELDS, DISCRETE
from .config import ARCH, MEMORY, VERSION, INDEX

FRAME = "Habitat scene origin, metres, Y up, XZ horizontal; transform poses into the original scene frame"
TYPES = dict(
    node=KINDS, relation=RELATIONS, numeric=FIELDS, edge=EDGE_FIELDS, attribute=DISCRETE
)


@dataclass(frozen=True)
class IndexedMapMemory:
    node_embeddings: torch.Tensor
    region_rows: torch.Tensor
    content_valid: torch.Tensor

    @property
    def region_content(self):
        return self.node_embeddings[self.region_rows]


def export_memory(m, raw, index, metadata):
    return dict(
        format_version=MEMORY,
        node_ids=raw["ids"],
        node_kind=raw["kind"],
        decision_flags=raw["decision_flags"],
        decision_edges=raw["decision_edges"],
        decision_features=raw["decision_features"],
        region_ids=[raw["ids"][j] for j in index["region_rows"]],
        **index,
        **{k: v.detach().cpu() for k, v in vars(m).items() if k != "region_rows"},
        coordinates=raw["x"][:, :3],
        coordinate_valid=raw["valid"][:, :3],
        sizes=raw["x"][:, 3:6],
        size_valid=raw["valid"][:, 3:6],
        other_numeric=raw["x"][:, 6:],
        other_valid=raw["valid"][:, 6:],
        edge_references={k: raw[k] for k in ("edge", "rel", "e", "ev")},
        records={k: raw[k] for k in ("labels", "attrs", "origins", "texts", "source")},
        metadata={
            **metadata,
            "architecture": "static_map_indexed",
            "version": VERSION,
            "storage_dtype": "float32",
            "index_contract_version": INDEX,
            "types": TYPES,
            "coordinate_frame": FRAME,
        },
    )


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    return a == b


class Directory:
    def __init__(self, data, expected=None):
        if data.get("format_version") != MEMORY:
            raise ValueError("expected StaticMap-512 indexed memory")
        self.data = d = data
        m = d["metadata"]
        for key, val in dict(
            version=VERSION,
            memory_dim=ARCH["memory_dim"],
            architecture="static_map_indexed",
            storage_dtype="float32",
            types=TYPES,
            coordinate_frame=FRAME,
            index_contract_version=INDEX,
        ).items():
            if m.get(key) != val:
                raise ValueError(key)
        if any(
            not m.get(k + "_hash")
            for k in ("checkpoint", "config", "schema", "map", "text_contract")
        ):
            raise ValueError("missing identity")
        for k, v in (expected or {}).items():
            if m.get(k) != v:
                raise ValueError("stale memory " + k)
        self.scene = m["scene"]
        if d["records"]["source"]["scene"] != self.scene:
            raise ValueError("building")
        self.nodes = {k: i for i, k in enumerate(d["node_ids"])}
        self.rooms = {k: i for i, k in enumerate(d["region_ids"])}
        n, r = len(self.nodes), len(self.rooms)
        if (
            n != len(d["node_ids"])
            or r != len(d["region_ids"])
            or n != len(d["node_kind"])
        ):
            raise ValueError("identity")
        nodes = d["node_embeddings"]
        if (
            nodes.shape != (n, m["memory_dim"])
            or nodes.dtype != torch.float32
            or not torch.isfinite(nodes).all()
            or "region_content" in d
            or "region_topology" in d
        ):
            raise ValueError("Expected a single node embedding table")
        if d["content_valid"].shape != (r, 3) or d["content_valid"].dtype != torch.bool:
            raise ValueError("region membership flags")
        for a, b in [("coordinates", "coordinate_valid"), ("sizes", "size_valid")]:
            if (
                d[a].shape != (n, 3)
                or d[b].shape != (n, 3)
                or d[b].dtype != torch.bool
                or not torch.isfinite(d[a][d[b]]).all()
            ):
                raise ValueError(a)
        role, edges, features = (
            d["decision_flags"],
            d["decision_edges"],
            d["decision_features"],
        )
        if (
            role.shape != (n, 2)
            or role.dtype != torch.bool
            or edges.dtype != torch.long
            or edges.shape != (2, len(features))
            or features.shape[1:] != (6,)
            or not torch.isfinite(features).all()
            or (edges < 0).any()
            or (edges >= n).any()
            or (role.any(1) & (d["node_kind"] != KINDS.index("geometry"))).any()
            or not role.any(1)[edges].all()
        ):
            raise ValueError("decision graph")
        rows = d["region_rows"]
        if [d["node_ids"][j] for j in rows] != d["region_ids"]:
            raise ValueError("region alignment")
        base = torch.zeros(n, dtype=torch.bool)
        base[rows] = d["base_region_mask"]
        raw = dict(kind=d["node_kind"], base_region=base, **d["edge_references"])
        from .map_index import build_index

        for k, v in build_index(raw).items():
            if not same(v, d[k]):
                raise ValueError("index " + k)
        self.lookup = {}
        for k in ("region_passage_index", "object_approach_index"):
            self.lookup[k] = {}
            for j, a in enumerate(d[k][0].tolist()):
                self.lookup[k].setdefault(a, []).append(j)

    def _records(self, rows):
        d = self.data
        return dict(
            scene=self.scene,
            rows=rows,
            node_ids=[d["node_ids"][j] for j in rows],
            **{
                k: d[k][rows]
                for k in (
                    "node_embeddings",
                    "node_kind",
                    "coordinates",
                    "coordinate_valid",
                    "sizes",
                    "size_valid",
                )
            },
        )

    def get_node_records(self, node_ids):
        return self._records([self.nodes[a] for a in node_ids])

    def get_region_directory(self, region_ids):
        ids = list(region_ids)
        rows = [self.rooms[k] for k in ids]
        return dict(
            scene=self.scene,
            region_ids=ids,
            node_embeddings=self.data["node_embeddings"][
                self.data["region_rows"][rows]
            ],
            rows=rows,
            **{
                k: self.data[k][rows]
                for k in (
                    "region_rows",
                    "base_region_mask",
                    "content_valid",
                )
            },
        )

    def get_region_members(self, region_ids, node_kinds=None, deduplicate=True):
        d = self.data
        ptr = d["region_member_ptr"]
        kinds = (
            None
            if node_kinds is None
            else {KINDS.index(k) if isinstance(k, str) else k for k in node_kinds}
        )
        rows = []
        for key in region_ids:
            r = self.rooms[key]
            rows.extend(
                j
                for j in d["region_member_rows"][ptr[r] : ptr[r + 1]].tolist()
                if kinds is None or int(d["node_kind"][j]) in kinds
            )
        return self._records(list(dict.fromkeys(rows)) if deduplicate else rows)

    def _links(self, k, rows):
        edges = self.data[k][:, [j for r in rows for j in self.lookup[k].get(r, [])]]
        return dict(index=edges, **self._records(edges[1].tolist()))

    def get_region_passages(self, region_ids):
        return self._links("region_passage_index", [self.rooms[a] for a in region_ids])

    def get_object_approaches(self, object_ids):
        rows = [self.nodes[a] for a in object_ids]
        if any(self.data["node_kind"][j] != KINDS.index("object") for j in rows):
            raise ValueError("expected object")
        return self._links("object_approach_index", rows)


def load_memory(path, expected=None):
    return Directory(load(Path(path)), expected)


def verify(reader, expected):
    if not same(expected, reader.data):
        raise ValueError("serialized data mismatch")
    ids = expected["node_ids"]
    if reader.get_node_records(ids)["node_ids"] != ids:
        raise ValueError("ID mismatch")
    for r, key in enumerate(expected["region_ids"]):
        p = expected["region_member_ptr"]
        rows = expected["region_member_rows"][p[r] : p[r + 1]].tolist()
        if reader.get_region_members([key])["rows"] != rows:
            raise ValueError("members")
        if not same(
            reader.get_region_directory([key])["node_embeddings"],
            expected["node_embeddings"][expected["region_rows"][[r]]],
        ):
            raise ValueError("directory")
    for k, fn, keys in [
        ("region_passage_index", reader.get_region_passages, expected["region_ids"]),
        (
            "object_approach_index",
            reader.get_object_approaches,
            [
                a
                for j, a in enumerate(ids)
                if expected["node_kind"][j] == KINDS.index("object")
            ],
        ),
    ]:
        if not same(fn(keys)["index"], expected[k]):
            raise ValueError(k)
    return dict(
        nodes=len(ids),
        regions=len(expected["region_ids"]),
        members=len(expected["region_member_rows"]),
        approaches=expected["object_approach_index"].size(1),
        passages=expected["region_passage_index"].size(1),
    )
