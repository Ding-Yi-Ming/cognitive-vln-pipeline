"""C8-J2. A single decision among STOP here and all legal local waypoints.

C8 learned binary STOP odds and a conditional waypoint ranking. Reconstruct
the joint distribution without comparing raw, shift-dependent waypoint
scores to STOP or fitting a validation cutoff.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


def action_scores(output, valid, temperature=1.0):
    """Softmax over the result gives [p(stop), p(go) * p(waypoint | go)].

    Exploration temperature affects conditional movement only. A dead end
    has a single admissible action, independent of the learned STOP odds.
    """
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
    if temperature <= 0:
        raise ValueError("Invalid movement temperature")
    padded = (moves / temperature).masked_fill(~valid, -torch.inf)
    conditional = padded.masked_fill(~valid.any(1, keepdim=True), 0.0).log_softmax(1)
    return torch.cat((stop[:, None], conditional.masked_fill(~valid, -torch.inf)), 1)


def marginal_objective(stop, selected_logp, reward, present, kl, beta):
    """Average over all possible STOP times on a group of sampled routes.

    Rows are independent movement samples for a single instruction. Columns
    are decisions, not edges. The missing probability after the last
    recorded decision receives zero success. The reach probabilities and
    leave-one-out baseline for movement credit are stop-gradient weights.
    """
    if (
        stop.ndim != 2
        or stop.shape[0] < 2
        or stop.shape[1] == 0
        or any(t.shape != stop.shape for t in (selected_logp, reward, present, kl))
        or present.dtype != torch.bool
    ):
        raise ValueError("Expected multiple complete movement samples")
    if (
        (~present[:, 0]).any()
        or (present[:, 1:] & ~present[:, :-1]).any()
        or ((reward != 0) & (reward != 1)).any()
        or ((stop < 0) | (stop > 1)).any()
    ):
        raise ValueError("Invalid prefix, label or STOP probability")
    stop = stop.masked_fill(~present, 0.0)
    go = 1 - stop
    after = go.cumprod(1)
    reach = torch.cat((torch.ones_like(stop[:, :1]), after[:, :-1]), dim=1)
    success = (reach * stop * reward).sum(dim=1)
    with torch.no_grad():
        # V(t+1) is the return after choosing the sampled movement at t.
        # Other independent paths are a baseline independent of this choice.
        following = torch.zeros_like(stop)
        for i in range(stop.size(1) - 2, -1, -1):
            following[:, i] = (
                stop[:, i + 1] * reward[:, i + 1] + go[:, i + 1] * following[:, i + 1]
            )
        other = (following.sum(0, keepdim=True) - following) / (stop.size(0) - 1)
        advantage = after * (following - other)
        # A movement can run into the edge budget. It still gets credit
        # (a zero future return) if sampled before the training horizon.
        moved = present.clone()
        moved[:, -1] = False
    reinforce = (advantage * selected_logp.masked_fill(~moved, 0.0)).sum(1)
    anchor = (reach.detach() * kl.masked_fill(~present, 0.0)).sum(1)
    loss = (-success - reinforce + beta * anchor).mean()
    return loss, success.detach(), after[:, -1].detach(), anchor.detach()


def choose(scores):
    """The same deterministic action for correction roll-ins and deployment."""
    return scores.argmax(dim=1)


class SamplingPolicy:
    """Reuse only inputs that are invariant within one no-grad rollout.

    Each active lane contributes exactly one row. When any lane finishes,
    recompute grounding on the smaller batch to preserve the model's original
    padding and floating point behaviour. Never retain tensors across updates.
    """

    def __init__(self, net, memory):
        if net.training or torch.is_grad_enabled():
            raise ValueError("Only frozen rollout steps can reuse scene features")
        self.net = net
        self.memory, self.descriptions = net.joint.map(
            net.maps(memory), net.reader.language.adapter
        )
        self.lanes = None

    def score(self, live, x, temperature):
        net, m = self.net, self.memory
        if net.training or torch.is_grad_enabled():
            raise ValueError("Cannot reuse rollout features during gradient replay")
        history, _ = net.history(x, m)
        h = history[x["episode"], x["step"]]
        task = net.reader.ask(h, x["rotation"], x["words"], x["mask"], x["episode"])
        z, _ = net.reader(m, task, x["position"], x["rotation"])
        lanes = tuple(live)
        if lanes != self.lanes:
            # RouteGrounding only reads the start pose, words, mask and map.
            self.prior, self.cells, _ = net.joint.ground(m, x, task, self.descriptions)
            self.lanes = lanes
        z, bias, plan = net.plan(m, x, z, task, net.joint.ground.strength * self.prior)
        plan["prior_logits"] = self.prior.masked_fill(
            ~plan["route_logits"].isfinite(), -torch.inf
        )
        scores, stop = net.head(z, x["geometry"], x["valid"])
        residual, finish = net.joint(m, x, z, task, plan, self.cells)
        out = SimpleNamespace(
            move_logits=scores + residual + bias, stop_logit=stop + finish
        )
        return action_scores(out, x["valid"], temperature)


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
        from cognitive_vln.static_map.evaluation import precision
        from cognitive_vln.static_map.scoring import reproducible_encoding
        from cognitive_vln.static_map.targets import to_device
        from cognitive_vln.static_map.views import clean_view

        s = m.scene
        if s not in self.allowed and (torch.is_grad_enabled() or s not in self.unseen):
            raise ValueError("Only training buildings may receive gradients")
        if s not in self.inputs:
            from keypoint_layout import SceneLayout

            # A training building may first be read by an inference probe.
            # Its constant tensors must remain usable in later backward passes.
            with torch.inference_mode(False), torch.no_grad(), reproducible_encoding():
                data = self.map_input(s)
                if (
                    data["scene"] != s
                    or data["ids"] != m.ids
                    or not torch.equal(data["index"]["region_rows"], m.regions.cpu())
                ):
                    raise ValueError("Navigation and map indices differ")
                self.inputs[s] = SceneLayout(
                    clean_view(to_device(data["inputs"], self.device)),
                    to_device(data["index"], self.device),
                    self.model.passage.steps,
                )
        with reproducible_encoding(), precision(self.device, self.precision):
            encoded = self.inputs[s].encode(self.model)
        local = self.project("local", encoded.node_embeddings)
        content = self.project("region_content", encoded.region_content)
        return replace(
            m,
            local=local.index_copy(0, m.regions, content),
            topology=self.project("region_topology", encoded.region_topology),
        )

    def map_input(self, scene):
        from cognitive_vln.static_map.common import load
        return load(self.root / "prepared" / (scene + ".pt"))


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
    c["name"] = "C8-J2"
    c["data"]["memory_root"] = str(NAV2 / "memories")
    c["training"].update(
        initialize=str(C8 / "best_rollout.pt"), freeze_map_backbone=False
    )
    c["policy"] = {
        "actions": "joint_stop_and_conditional_waypoints",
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
