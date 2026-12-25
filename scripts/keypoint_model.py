"""K4 uses J2's learned map and reader, followed by a new full-map decoder."""

from dataclasses import dataclass
from pathlib import Path

import torch
from c8_actions import C8, NAV2, SOURCE, Nav2
from keypoint_paths import PointIndex
from keypoint_policy import KeypointPolicy

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter, graph_evidence
from cognitive_vln.static_map.common import file_info

J2 = Path("runs/map_point_policy_c8_j2")
BEST = J2 / "mixed" / "best.pt"


def configure(out, training):
    c = read(J2 / "data/config.json")
    model = c["model"]
    model.pop("route_centers")
    # J2 shared the old action width with its semantic graph. Preserve that
    # checkpoint's graph layers while matching the new decoder to the reader.
    model["semantic_dim"] = model["action_dim"]
    model["action_dim"] = model["hidden_dim"]
    c["history"].update(mode="physical_edge_events", execution_events=True)
    c.update(
        run=str(out),
        name=f"K4-{model['action_dim']}-J2-reader-global-keypoints",
        candidates={
            "mode": "all_reachable_geometry",
            "normalization": "single_global_softmax",
            "allow_revisit": True,
        },
        labels={
            "move": "all_order_preserving_shortest_segments",
            "stop": "first_demonstrated_stop",
            "goal": "final_geometry_point",
        },
        policy={
            "actions": "predict_remaining_keypoints_execute_first",
            "edge_budget": read(J2 / "data/budget.json")["max_moves"],
            "shared_candidate_scorer": True,
        },
        map_architecture=read(NAV2 / "resolved_config.json")["architecture"],
        training=training,
    )
    root = out / "data"
    root.mkdir(parents=True)
    for path in (
        J2 / "data/budget.json",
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
    topology: torch.Tensor
    descriptions: torch.Tensor
    flags: torch.Tensor
    links: torch.Tensor
    link_features: torch.Tensor
    link_counts: torch.Tensor
    members: torch.Tensor
    index: PointIndex
    rows: torch.Tensor
    approach: torch.Tensor


class GraphInputs(MemoryAdapter):
    """Use only the raw graph for geometry, language and action indexing."""

    def memory(self, graph, device):
        d = self.d
        valid = d["coordinate_valid"].all(1)
        index = PointIndex(graph)
        approach = torch.zeros(len(graph.ids), dtype=torch.bool)
        approach[d["object_approach_index"][1]] = True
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
            torch.as_tensor(index.rows, device=device),
            approach.to(device),
        )


class KeypointMaps(Nav2):
    """Reuse J2's map inputs and projection. No local candidates or route centers."""

    def __init__(self, c, english, device):
        parent = read(C8 / "data/ready.json")["static_source"]["run_id"]
        super().__init__(NAV2, parent, device)
        self.config = c
        if self.allowed != set(english["train"]) or self.unseen != set(
            english["unseen"]
        ):
            raise ValueError("Map and navigation splits disagree")
        self.memories = {}
        for split, scenes in (("train", self.allowed), ("val_unseen", self.unseen)):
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
                self.memories[scene] = adapter.memory(graph, self.device)
            print("maps ready", split, len(scenes), flush=True)

    def forward(self, base):
        if base is not self.memories[base.scene] or (
            base.scene in self.unseen and self.training
        ):
            raise ValueError("Unexpected or training-time validation inputs")
        return super().forward(base)


def initialize(c, info, device):
    """Load the selected mixed checkpoint once. Never construct its old decoder."""
    setup = read(J2 / "setup.json")
    best = read(J2 / "mixed/best.json")
    state = torch.load(BEST, map_location="cpu", weights_only=True, mmap=True)
    if (
        setup["snapshot"] != SOURCE
        or state["format"] != setup["format"]
        or state["arm"] != "mixed"
        or state["epoch"] != best["epoch"]
        or best["split"] != "val_unseen"
        or best["episodes"] != 1839
        or read(J2 / "mixed_verify.exit") != 0
    ):
        raise ValueError("Expected the verified J2 mixed winner")
    net = KeypointPolicy(c)
    front = net.initialize_front(state["policy"])
    maps = KeypointMaps(c, info, device)
    maps.load_state_dict(state["maps"], strict=True)
    imported = sum(front.values())
    fresh = sum(p.numel() for p in net.navigation.parameters())
    if imported + fresh != net.parameter_counts()["total"]:
        raise ValueError("Unexpected weights outside the reader and new decoder")
    provenance = {
        "source": file_info(BEST),
        "epoch": state["epoch"],
        "inherited_front": front,
        "inherited_map": sum(
            p.numel() for p in maps.model.parameters() if p.requires_grad
        ),
        "inherited_projection": sum(p.numel() for p in maps.projection.parameters()),
        "new_navigation": fresh,
    }
    return net.to(device), maps, provenance
