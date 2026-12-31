"""Train a full-map keypoint policy on raw static semantic graphs."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import torch
from c8_actions import C8, NAV2
from keypoint_paths import PointIndex
from keypoint_policy import KeypointPolicy
from keypoint_yaw import map_view

from cognitive_vln.map_policy.config import read, static_source, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter, graph_evidence
from keypoint_layers import FlatGraph
from cognitive_vln.static_map.data import KINDS
from cognitive_vln.static_map.passage import connectivity

J2 = Path("runs/map_point_policy_c8_j2")


def configure(out, training):
    c = read(J2 / "data/config.json")
    model = c["model"]
    model.pop("route_centers")
    model.update(action_dim=model["hidden_dim"], interaction_rounds=2)
    c["history"] = dict(type="causal_tree_transformer", num_layers=2, execution_events=True)
    c.update(
        run=str(out), name="flat-graph-joint-route-goal",
        candidates=dict(mode="all_reachable_geometry", normalization="joint_segment_destination",
                        allow_revisit=True),
        labels=dict(move="all_executable_prefixes_with_reference_endpoint",
                    stop="full_end_ignore_earlier_final_suffix",
                    goal="aligned_endpoint_and_train_success_set"),
        policy=dict(actions="stop_or_executable_segment", edge_budget=read(J2 / "data/budget.json")["max_moves"]),
        map_architecture=dict(type="flat_relational_transformer", layers=3),
        training=training,
    )
    root = out / "data"
    root.mkdir(parents=True)
    for path in (
        J2 / "data/budget.json",
        C8 / "data/val_seen-episodes.json",
        J2 / "data/val_unseen-episodes.json",
        J2 / "data/words",
        *(J2 / "data").glob("*.graph"),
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
    native: torch.Tensor
    descriptions: torch.Tensor
    flags: torch.Tensor
    links: torch.Tensor
    link_features: torch.Tensor
    link_counts: torch.Tensor
    members: torch.Tensor
    index: PointIndex
    rows: torch.Tensor
    approach: torch.Tensor
    passages: torch.Tensor
    axes: Optional[torch.Tensor] = None


class GraphInputs(MemoryAdapter):
    """Use only the raw graph for geometry, language and action indexing."""

    def __init__(self, c, scene):
        # The directory also stores learned embeddings. Memory-map the file
        # and select only source fields, never materialize any encoded tensors.
        self.scene = scene
        self.map_text = c["data"]["map_text"]
        path = Path(c["data"]["memory_root"]) / (scene + ".pt")
        data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        origin = data["records"]["source"]
        if "surface_protocol" in c["data"]:
            # Complete maps are indexed directly from the official export,
            # without any embeddings or metadata from a static checkpoint.
            root = path.parent.parent
            record = read(root / "graphs.json")["maps"][scene]
            audited = read(root / "surface-audit.json")[record["split"]]["scenes"][scene]
            stat = Path(record["path"]).stat()
            if (record["protocol"] != c["data"]["surface_protocol"]
                    or record["bytes"] != stat.st_size or record["mtime_ns"] != stat.st_mtime_ns
                    or origin["scene"] != scene or any(record[k] != v for k, v in origin.items())
                    or audited["nodes"] != record["nodes"] or audited["islands"] != record["islands"]
                    or audited["directed_edges"] != record["edges"]):
                raise ValueError(f"Unverified surface input for {scene}")
        elif (any(data["metadata"].get(k) != v for k, v in static_source(c).items())
                or data["metadata"]["scene"] != scene or origin["scene"] != scene):
            raise ValueError(f"Stale graph directory in {scene}")
        self.d = {k: data[k] for k in (
            "node_ids", "node_kind", "coordinates", "coordinate_valid", "records",
            "edge_references", "decision_flags", "decision_edges", "decision_features",
            "object_approach_index", "region_rows", "region_member_ptr",
            "region_member_rows", "region_passage_index", "node_region_ptr", "base_region_mask",
        )}

    def memory(self, graph, device):
        d = self.d
        valid = d["coordinate_valid"].all(1)
        index = PointIndex(graph)
        approach = torch.zeros(len(graph.ids), dtype=torch.bool)
        approach[d["object_approach_index"][1]] = True
        arrays = (
            None,
            d["coordinates"].masked_fill(~valid[:, None], 0),
            d["node_kind"],
            valid,
            d["region_rows"],
            None,
            *graph_evidence(d, self.scene, self.map_text),
        )
        base = KeypointMap(
            self.scene,
            d["node_ids"],
            *(x.to(device) if x is not None else None for x in arrays),
            index,
            torch.as_tensor(index.rows, device=device),
            approach.to(device),
            room_edges(d, device),
        )
        return base


def room_edges(index, device):
    pairs = connectivity(index).nonzero().T
    return index["region_rows"][pairs].to(device)


class KeypointMaps(torch.nn.Module):
    """Raw scene directories are immutable. Only the new graph layers are learned."""
    def __init__(self, c, english, device, *, shared_training_encoder=None):
        super().__init__()
        self.device = torch.device(device)
        self.load_split()
        self.model = FlatGraph(c).to(device) if shared_training_encoder is None else shared_training_encoder
        self.eval()
        self.config = c
        if self.allowed != set(english["train"]) or self.unseen != set(
            english["unseen"]
        ):
            raise ValueError("Map and navigation splits disagree")
        self.memories = {}
        self.graphs = {}
        for split, scenes in (("train", self.allowed), ("val_unseen", self.unseen)):
            if shared_training_encoder is not None and split != "train":
                continue
            for scene in sorted(scenes):
                adapter = GraphInputs(c, scene)
                graph = GeometryGraph.load(c, scene)
                keep = adapter.verified_edges()[0]
                if (
                    adapter.d["node_ids"] != graph.ids
                    or set(keep.nonzero().flatten().tolist()) != set(graph.links)
                    or not torch.equal(
                        adapter.d["coordinates"][keep], torch.as_tensor(graph.xyz)[keep]
                    )
                ):
                    raise ValueError(f"Stale action graph in {scene}")
                self.graphs[scene] = graph
                self.memories[scene] = adapter.memory(graph, self.device)
            print("maps ready", split, len(scenes), flush=True)

    def load_split(self):
        split = read(NAV2 / "split_manifest.json")
        self.allowed, self.unseen = set(split["train"]), set(split["val_unseen"])
        if self.allowed & (self.unseen | set(split["test"])):
            raise ValueError("Invalid training buildings")

    def forward(self, base, *, turns=0, hide_region_text=False):
        if base is not self.memories[base.scene] or (
            base.scene not in self.allowed and
            (self.training or torch.is_grad_enabled() or base.scene not in self.unseen)
        ):
            raise ValueError("Unverified or training-time validation building")
        base = map_view(base, turns)
        prepare = getattr(self, "prepare_frame", None)
        if prepare is not None:
            base, axes = prepare(base)
            base = replace(base, axes=axes)
        if hide_region_text:
            if base.scene not in self.allowed or not self.model.training or not torch.is_grad_enabled():
                raise ValueError("Only training demonstrations can hide region descriptions")
            # Remove the name and typical-object summary before either graph
            # attention or the independent landmark read sees the descriptions.
            rows = (base.kind == KINDS.index("region"))[:, None]
            base = replace(base, descriptions=base.descriptions.masked_fill(rows, 0))
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda", dtype=torch.bfloat16):
            native, local = self.model(base)
        return replace(base, native=native, local=local)

    def audit_groups(self):
        return {"flat_map": (self.model,)}


def initialize(c, info, device):
    net = KeypointPolicy(c).to(device)
    maps = KeypointMaps(c, info, device)
    return net, maps, dict(random_policy=net.parameter_counts()["total"],
                           trainable_map=sum(p.numel() for p in maps.parameters()),
                           navigation_initialization="random")
