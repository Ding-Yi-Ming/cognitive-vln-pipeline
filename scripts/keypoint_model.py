"""Train a full-map keypoint policy with independently pretrained static maps."""

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from c8_actions import C8, NAV2, Nav2
from keypoint_paths import PointIndex
from keypoint_policy import KeypointPolicy

from cognitive_vln.map_policy.config import read, static_source, write
from cognitive_vln.map_policy.geometry_graph import GeometryGraph
from cognitive_vln.map_policy.memory_adapter import MemoryAdapter, graph_evidence
from cognitive_vln.static_map.common import file_info
from cognitive_vln.static_map.passage import connectivity

J2 = Path("runs/map_point_policy_c8_j2")


def configure(out, training):
    c = read(J2 / "data/config.json")
    model = c["model"]
    model.pop("route_centers")
    # Keep the semantic graph width independent of the 512-dimensional decoder.
    model["semantic_dim"] = model["action_dim"]
    model["action_dim"] = model["hidden_dim"]
    c["history"].update(mode="physical_edge_events", execution_events=True)
    c.update(
        run=str(out),
        name=f"R2R-{model['action_dim']}-rolling-global-keypoints",
        candidates={
            "mode": "all_reachable_geometry",
            "normalization": "single_global_softmax",
            "allow_revisit": True,
        },
        labels={
            "move": "executor_first_edge_mass_and_order_preserving_shortest_segments",
            "plan": "all_complete_minimum_decision_legal_suffixes",
            "stop": "positive_at_full_end_ignore_continuous_final_success_suffix",
            "history": "replay_observed_near_failure_with_successful_far_alternative",
            "goal": "aligned_endpoint_and_train_success_set",
        },
        policy={
            "actions": "predict_remaining_keypoints_execute_first",
            "edge_budget": read(J2 / "data/budget.json")["max_moves"],
            "shared_candidate_scorer": True,
        },
        map_architecture=({"type": "raw_graph"} if training.get("raw_map_control")
                          else read(NAV2 / "resolved_config.json")["architecture"]),
        training=training,
    )
    if training.get("point_descriptions"):
        c["policy"]["point_descriptions"] = True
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

    def __init__(self, c, scene, *, raw=False):
        self.raw = raw
        if not raw:
            super().__init__(c, scene)
            return
        # The directory also stores learned embeddings. Memory-map the file
        # and select only source fields, never materialize any encoded tensors.
        self.scene = scene
        self.map_text = c["data"]["map_text"]
        path = Path(c["data"]["memory_root"]) / (scene + ".pt")
        data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        expected = {"scene": scene, **static_source(c)}
        if (any(data["metadata"].get(k) != v for k, v in expected.items())
                or data["records"]["source"]["scene"] != scene):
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
            None if self.raw else d["node_embeddings"],
            d["coordinates"].masked_fill(~valid[:, None], 0),
            d["node_kind"],
            valid,
            d["region_rows"],
            None if self.raw else d["region_topology"],
            *graph_evidence(d, self.scene, self.map_text),
        )
        base = KeypointMap(
            self.scene,
            d["node_ids"],
            *(x.to(device) if x is not None else None for x in arrays),
            index,
            torch.as_tensor(index.rows, device=device),
            approach.to(device),
        )
        return raw_features(base, d) if self.raw else base


def raw_features(base, index):
    """One record per node, one per room's direct neighbors. No learned encoding."""
    if base.local is not None or base.topology is not None:
        raise ValueError("Raw graph control received encoded features")
    if not torch.equal(base.regions.cpu(), index["region_rows"]):
        raise ValueError("Mismatched room directory")
    # No world-coordinate origin specific to a building. The existing reader
    # still gets exact xyz, pose, heading, distances and the full action graph.
    xyz = base.xyz.float()
    delta = (xyz - xyz[base.rows].mean(0)).masked_fill(~base.valid[:, None], 0)
    labels = base.descriptions.float()
    local = torch.cat((torch.nn.functional.layer_norm(labels, (labels.size(1),)),
                       delta / (1 + delta.norm(dim=1, keepdim=True)),
                       base.valid[:, None].float(), base.flags.float()), dim=1)
    # A fixed mean of raw adjacent-room records preserves the reader's room
    # slot layout. Only real crossings count. Isolated rooms get zero.
    adj = connectivity(index).to(device=xyz.device, dtype=torch.float32)
    neighbors = (adj @ local[base.regions]) / adj.sum(1, keepdim=True).clamp_min(1)
    return replace(base, local=local, topology=neighbors)


class KeypointMaps(Nav2):
    """Reuse J2's map inputs and projection. No local candidates or route centers."""

    def __init__(self, c, english, device, *, scratch=False):
        self.raw = c["map_architecture"].get("type") == "raw_graph"
        if self.raw:
            torch.nn.Module.__init__(self)
            self.device = torch.device(device)
            self.load_split()
            # Frozen text, centered xyz, coordinate validity and two graph flags.
            self.projection = torch.nn.Linear(c["model"]["text_dim"] + 6,
                                               c["model"]["hidden_dim"], bias=False).to(device)
            self.eval()
        elif scratch:
            self.fresh_encoder(c, device)
        else:
            parent = read(C8 / "data/ready.json")["static_source"]["run_id"]
            super().__init__(NAV2, parent, device)
        self.config = c
        if self.allowed != set(english["train"]) or self.unseen != set(
            english["unseen"]
        ):
            raise ValueError("Map and navigation splits disagree")
        self.memories = {}
        self.graphs = {}
        for split, scenes in (("train", self.allowed), ("val_unseen", self.unseen)):
            for scene in sorted(scenes):
                adapter = GraphInputs(c, scene, raw=self.raw)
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

    def fresh_encoder(self, c, device):
        """Only the input vocabulary and architecture are reused, never parameters."""
        from cognitive_vln.static_map.common import load
        from cognitive_vln.static_map.model import IndexedMapEncoder

        torch.nn.Module.__init__(self)
        self.root, self.device = NAV2, torch.device(device)
        self.load_split()
        # The exported data schema is stored alongside the old encoder.
        schema = load(NAV2 / "encoder_only.pt")["schema"]
        arch = c["map_architecture"]
        self.model = IndexedMapEncoder(schema, c["model"]["text_dim"], arch).to(device)
        for name, p in self.model.named_parameters():
            p.requires_grad_(".attention.lin_skip." not in name)
        self.projection = torch.nn.ParameterDict()
        for key in ("local", "region_content", "region_topology"):
            w = torch.empty(arch["memory_dim"], c["model"]["hidden_dim"], device=device)
            self.projection[key + "_w"] = torch.nn.Parameter(torch.nn.init.xavier_uniform_(w))
            self.projection[key + "_b"] = torch.nn.Parameter(w.new_zeros(w.size(1)))
        self.precision = c["training"]["precision"]
        self.inputs = {}
        self.eval()

    def forward(self, base):
        if base is not self.memories[base.scene] or (
            base.scene in self.unseen and self.training
        ):
            raise ValueError("Unexpected or training-time validation inputs")
        if self.raw:
            if base.scene not in self.allowed and (torch.is_grad_enabled() or base.scene not in self.unseen):
                raise ValueError("Only training buildings may receive gradients")
            return replace(base, local=self.projection(base.local), topology=self.projection(base.topology))
        return super().forward(base)

    def audit_groups(self):
        groups = {"projection": (self.projection,)}
        if not self.raw:
            groups["map_encoder"] = (self.model,)
        return groups


def initialize(c, info, device):
    net = KeypointPolicy(c)
    maps = KeypointMaps(c, info, device)
    provenance = {
        "map_source": file_info(NAV2 / "encoder_only.pt"),
        "projection_source": file_info(NAV2.parent.parent / "train_alignment.pt"),
        "random_policy": net.parameter_counts()["total"],
        "trainable_map": sum(p.numel() for p in maps.parameters() if p.requires_grad),
        "navigation_initialization": "random; no deleted K5 or old navigation weights",
    }
    return net.to(device), maps, provenance
