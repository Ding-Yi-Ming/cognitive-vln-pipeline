"""C8-J1. Slot zero means STOP here. All remaining slots are legal local waypoints.

ETP-R1 (arXiv:2512.20940, ss_trainer_ETP_R1.py) uses one distribution over
STOP and graph actions. Here multiple waypoint actions can be equivalent,
and STOP never teleports the agent to an earlier node.
"""

from dataclasses import replace
from pathlib import Path

import torch
from torch import nn


def action_scores(output, valid):
    """Keep the native C8 scores. No per-head probability or stopping cutoff."""
    moves = output.move_logits.float()
    stop = output.stop_logit.float()
    if (
        valid.dtype != torch.bool
        or moves.shape != valid.shape
        or stop.shape != valid.shape[:1]
    ):
        raise ValueError("Inconsistent action slots")
    if not (stop.isfinite().all() & (moves.isfinite() | ~valid).all()):
        raise ValueError("Non-finite legal action")
    return torch.cat((stop[:, None], moves.masked_fill(~valid, -torch.inf)), 1)


def action_targets(valid, positive, stop, reliable):
    if (positive & ~valid).any() or (stop & positive.any(1)).any():
        raise ValueError("Contradictory or padded expert action")
    # When a demonstration says continue but its exact waypoint is missing,
    # supervise only that event. No arbitrary waypoint is chosen as a target.
    moves = torch.where(positive.any(1, keepdim=True), positive, valid & ~stop[:, None])
    return torch.cat((stop[:, None], moves), 1) & reliable[:, None]


def action_loss(scores, targets, weight):
    """Negative log probability of the union of all acceptable actions."""
    if (targets & ~scores.isfinite()).any() or (weight < 0).any():
        raise ValueError("Invalid action supervision")
    used = targets.any(1) & (weight > 0)
    if not used.any():
        return scores[:, 0].sum() * 0
    z = scores[used]
    loss = z.logsumexp(1) - z.masked_fill(~targets[used], -torch.inf).logsumexp(1)
    return (loss * weight[used]).sum() / weight[used].sum()


def choose(scores):
    """The same deterministic action for correction roll-ins and deployment."""
    return scores.argmax(dim=1)


class Nav2(nn.Module):
    """Encode the current building with gradients; cache only its immutable inputs."""

    def __init__(self, root: Path, parent: str, device):
        super().__init__()
        from cognitive_vln.static_map.common import load, read
        from cognitive_vln.static_map.inference import open_encoder

        self.root = root
        self.device = torch.device(device)
        split = read(root / "split_manifest.json")
        self.allowed = set(split["train"])
        self.unseen = set(split["val_unseen"])
        alignment = load(root.parent.parent / "train_alignment.pt")
        reader = open_encoder(root / "encoder_only.pt", self.device)
        manifest = read(root / "export_manifest.json")
        if (
            set(alignment["scenes"]) != self.allowed
            or alignment["parent"] != parent
            or alignment["source"] != reader.meta["run_id"]
            or any(
                reader.meta[k] != manifest[k]
                for k in ("run_id", "epoch", "checkpoint_hash", "config_hash")
            )
            or self.allowed.intersection(self.unseen | set(split["test"]))
            or len(self.allowed) != 61
            or len(self.unseen) != 11
        ):
            raise ValueError("Nav2 provenance or training split mismatch")
        self.model = reader.model
        self.precision = reader.cfg["training"]["precision"]
        # TransformerConv creates unused lin_skip tensors with root_weight=False.
        # Leave those unused tensors out of optimization, as in Nav2 pretraining.
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(".attention.lin_skip." not in name)
        self.projection = nn.ParameterDict()
        for key, (w, b) in alignment["mapping"].items():
            self.projection[key + "_w"] = nn.Parameter(w.to(device))
            self.projection[key + "_b"] = nn.Parameter(b.to(device))
        self.inputs = {}
        self.eval()  # deterministic map view, independent of gradient tracking

    def project(self, key, x):
        return x.float() @ self.projection[key + "_w"] + self.projection[key + "_b"]

    def forward(self, m):
        from cognitive_vln.static_map.common import load
        from cognitive_vln.static_map.evaluation import precision
        from cognitive_vln.static_map.scoring import reproducible_encoding
        from cognitive_vln.static_map.targets import to_device
        from cognitive_vln.static_map.views import clean_view

        s = m.scene
        if s not in self.allowed and (torch.is_grad_enabled() or s not in self.unseen):
            raise ValueError("Only training buildings may receive gradients")
        if s not in self.inputs:
            data = load(self.root / "prepared" / (s + ".pt"))
            if (
                data["scene"] != s
                or data["ids"] != m.ids
                or not torch.equal(data["index"]["region_rows"], m.regions.cpu())
            ):
                raise ValueError("Navigation and map indices differ")
            self.inputs[s] = (
                clean_view(to_device(data["inputs"], self.device)),
                to_device(data["index"], self.device),
            )
        with reproducible_encoding(), precision(self.device, self.precision):
            encoded = self.model(*self.inputs[s])
        local = self.project("local", encoded.node_embeddings)
        content = self.project("region_content", encoded.region_content)
        return replace(
            m,
            local=local.index_copy(0, m.regions, content),
            topology=self.project("region_topology", encoded.region_topology),
        )


C8 = Path("runs/map_point_policy_joint_c8")
NAV2 = Path("runs/static_map_spatial_c9/seed_173/neobert")
SOURCE = "41ea189d58705032ef64c68a355810a7637a7693"


def initialize(out, device):
    """Reuse only C8's graph and annotation files. Read Nav2's own directory."""
    from cognitive_vln.map_policy import export
    from cognitive_vln.map_policy.config import protocol, read, write

    source = NAV2.parent.parent
    if (source / "revision.txt").read_text().strip() != SOURCE or Path(
        export.__file__
    ).resolve().parents[2] != Path(
        (source / "source.path").read_text().strip()
    ).resolve():
        raise ValueError(
            "Use the recorded Nav2 snapshot containing the unchanged C8 policy"
        )
    origin = C8 / "data"
    c = read(origin / "config.json")
    contract = read(origin / "ready.json")
    if contract != protocol(c):
        raise ValueError("The reference C8 data have changed")
    net, _ = export.restore(C8 / "best_rollout.pt", c, device)
    maps = Nav2(NAV2, contract["static_source"]["run_id"], device)
    c["run"] = str(out)
    c["name"] = "C8-J1"
    c["data"]["memory_root"] = str(NAV2 / "memories")
    c["training"].update(
        initialize=str(C8 / "best_rollout.pt"), freeze_map_backbone=False
    )
    c["policy"] = {
        "actions": "stop_here_and_legal_waypoints",
        "shared_candidate_scorer": True,
    }
    data = out / "data"
    data.mkdir(parents=True, exist_ok=False)
    for p in origin.iterdir():
        if p.name not in ("ready.json", "config.json", "auxiliary"):
            (data / p.name).symlink_to(p.resolve(strict=True))
    expected = protocol(c)
    if (
        dict(
            contract,
            static_source=expected["static_source"],
            data=dict(contract["data"], memory_root=c["data"]["memory_root"]),
        )
        != expected
    ):
        raise ValueError("Changed graph, text, history or action protocol")
    write(data / "config.json", c)
    write(data / "ready.json", expected)
    return c, net, maps
