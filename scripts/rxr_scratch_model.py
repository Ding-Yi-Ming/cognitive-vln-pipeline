"""Construct the joint point policy and its map encoder from raw inputs only."""

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import torch
from c8_equal_routes import C8, NAV2, read
from keypoint_paths import RegionIndex
from torch import nn

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter, graph_evidence
from cognitive_vln.static_map.common import load
from cognitive_vln.static_map.dataset import Dataset
from cognitive_vln.static_map.evaluation import precision
from cognitive_vln.static_map.map_index import DIRECT, build_index
from cognitive_vln.static_map.memory import export_memory
from cognitive_vln.static_map.model import IndexedMapEncoder
from cognitive_vln.static_map.targets import to_device
from cognitive_vln.static_map.views import clean_view


def configure(out, training):
    c = read(C8 / "config.json")
    c["data"].pop("memory_root")
    c["model"].pop("route_centers")
    c["history"].update(mode="physical_edge_events", execution_events=True)
    c.update(
        run=str(out),
        name="K2-English-rolling-plan",
        candidates={
            "mode": "native_regions",
            "search": "exact_region_probability_bound",
            "allow_revisit": True,
        },
        labels={
            "move": "all_order_preserving_shortest_segments",
            "stop": "first_demonstrated_stop",
        },
        policy={
            "actions": "predict_remaining_keypoints_execute_first",
            "edge_budget": read(C8 / "budget.json")["max_moves"],
            "shared_candidate_scorer": True,
        },
        map_architecture=read(NAV2 / "resolved_config.json")["architecture"],
        training=training,
    )
    root = out / "data"
    root.mkdir(parents=True)
    for path in (
        C8 / "budget.json",
        C8 / "val_unseen-episodes.json",
        C8 / "words",
        *C8.glob("*.graph"),
    ):
        (root / path.name).symlink_to(path.resolve(strict=True))
    write(root / "config.json", c)
    return c


@dataclass(frozen=True)
class KeypointMap:
    scene: str
    ids: list
    local: torch.Tensor
    xyz: torch.Tensor
    kind: torch.Tensor
    valid: torch.Tensor
    regions: torch.Tensor
    topology: torch.Tensor
    descriptions: torch.Tensor
    flags: torch.Tensor
    links: torch.Tensor
    link_features: torch.Tensor
    link_counts: torch.Tensor
    members: torch.Tensor
    index: RegionIndex
    sizes: torch.Tensor
    offsets: torch.Tensor
    component: torch.Tensor
    rows: torch.Tensor
    owner: torch.Tensor


class GraphInputs(MemoryAdapter):
    """Use only the raw graph for geometry, language and action indexing."""

    def __init__(self, c, scene, raw, index):
        self.scene = scene
        self.model = c["model"]
        self.map_text = c["data"]["map_text"]
        # Shape-compatible placeholders. Both are replaced on every forward.
        d = c["map_architecture"]["memory_dim"]
        empty = SimpleNamespace(
            node_embeddings=torch.zeros(len(raw["ids"]), d),
            region_topology=torch.zeros(len(index["region_rows"]), d),
        )
        self.d = export_memory(empty, raw, index, {})

    def directory(self, graph, device):
        d = self.d
        valid = d["coordinate_valid"].all(1)
        owner = [-1] * len(graph.ids)
        region = torch.arange(len(d["region_rows"])).repeat_interleave(
            d["region_member_ptr"].diff()
        )
        for u, r, kind in zip(
            d["region_member_rows"].tolist(),
            region.tolist(),
            d["region_member_source"].tolist(),
            strict=True,
        ):
            if (kind & DIRECT) and u in graph.links:
                if owner[u] >= 0 and owner[u] != r:
                    raise ValueError("Ambiguous direct region for a physical point")
                owner[u] = r
        index = RegionIndex(graph, owner)
        arrays = (
            d["node_embeddings"],
            d["coordinates"].masked_fill(~valid[:, None], 0),
            d["node_kind"],
            valid,
            d["region_rows"],
            d["region_topology"],
            *graph_evidence(d, self.scene, self.map_text),
        )
        return KeypointMap(
            self.scene,
            d["node_ids"],
            *(x.to(device) for x in arrays),
            index,
            *(
                torch.as_tensor(v, device=device)
                for v in (
                    index.sizes,
                    index.offsets,
                    index.component,
                    index.rows,
                    index.owner,
                )
            ),
        )


class FreshMaps(nn.Module):
    def __init__(self, c, english, device):
        super().__init__()
        self.device = torch.device(device)
        self.config = c
        root = Path(c["data"]["map_text"])
        train = Dataset(root, "train", "neobert")
        val = Dataset(root, "val_unseen", "neobert", vocabulary=train.vocabulary)
        self.allowed = set(train.scenes)
        self.unseen = set(val.scenes)
        if (
            self.allowed != set(english["train"])
            or self.unseen != set(english["unseen"])
            or self.allowed & self.unseen
            or len(self.allowed) != 61
            or len(self.unseen) != 11
        ):
            raise ValueError("Map and navigation splits disagree")
        self.model = IndexedMapEncoder(
            train.schema, train.meta["dimension"], c["map_architecture"]
        )
        self.model.inventory.fit(train)
        for name, p in self.model.named_parameters():
            # TransformerConv has no skip path with root_weight=False.
            p.requires_grad_(".attention.lin_skip." not in name)
        self.model.to(self.device)
        self.inputs = {}
        self.memories = {}
        for dataset in (train, val):
            for scene in dataset.scenes:
                g = dataset.graphs[scene]
                index = build_index(g)
                raw = load(root / "graphs" / f"{scene}.pt")
                adapter = GraphInputs(c, scene, raw, index)
                graph = GeometryGraph.load(c, scene)
                keep = adapter.verified_edges()[0]
                if (
                    raw["ids"] != graph.ids
                    or raw["ids"] != dataset.ids[scene]
                    or set(keep.nonzero().flatten().tolist()) != set(graph.links)
                    or not torch.equal(
                        raw["x"][keep, :3], torch.as_tensor(graph.xyz)[keep]
                    )
                ):
                    raise ValueError(f"Stale action graph in {scene}")
                self.memories[scene] = adapter.directory(graph, self.device)
                self.inputs[scene] = (
                    clean_view(to_device(g, self.device)),
                    to_device(index, self.device),
                )
            print("raw maps ready", dataset.split, len(dataset.scenes), flush=True)

    def forward(self, base):
        s = base.scene
        if s not in self.allowed and (
            s not in self.unseen or self.training or torch.is_grad_enabled()
        ):
            raise ValueError("Validation maps are inference only")
        if base is not self.memories[s]:
            raise ValueError("Unexpected scene inputs")
        with precision(self.device, "bf16"):
            m = self.model(*self.inputs[s])
        if not torch.equal(base.regions, m.region_rows):
            raise ValueError("Region row mismatch")
        return replace(
            base, local=m.node_embeddings.float(), topology=m.region_topology.float()
        )
