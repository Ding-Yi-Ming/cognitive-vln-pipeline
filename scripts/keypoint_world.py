"""Read a provisional route in local frames. All columns are physical, not graph rows."""

from dataclasses import dataclass

import torch
from keypoint_layers import Block, mlp
from keypoint_diffusion import route_slots
from keypoint_policy import relative
from torch import nn
from torch.nn import functional as F

SITES = 3  # departure, interior arrival, last arrival
DIM = 128
AUX_WEIGHT = 0.15


@torch.inference_mode(False)
@torch.no_grad()
def prepare_scene(m, *, tables=None):
    """Static, label-free inputs. Do not cache a learned map or a language feature."""
    device = m.rows.device
    with torch.autocast(device.type, enabled=False):
        meters, paths = m.index.distances(events=True) if tables is None else tables
        paths = torch.as_tensor(paths, device=device)
        linked, points = m.links[:, m.link_features[:, -1].bool()]
        column = torch.full_like(m.kind, -1, dtype=torch.long)
        column[m.rows] = torch.arange(len(m.rows), device=device)
        keep = (column[points] >= 0) & m.valid[linked]
        # Only verified approach links carry a walking distance. An unbound
        # annotation can still be local evidence in its own recorded room.
        landmark = (m.kind == 1) & m.valid
        landmark[linked[keep]] = True
        objects = landmark.nonzero().flatten()
        inv = torch.searchsorted(objects, linked[keep])
        points = column[points[keep]]
        # A landmark can have many approach links. Each instance gets one vote.
        costs = m.xyz.new_full((len(m.rows), len(objects)), torch.inf)
        if len(points):
            distance = torch.as_tensor(meters, device=device)
            costs.scatter_reduce_(
                1, inv[None].expand(len(costs), -1), distance[:, points], reduce="amin"
            )
        separation = torch.cdist(m.xyz[m.rows].float(), m.xyz[objects].float())
        costs = (costs + 0.2 * separation).masked_fill(
            (costs >= 3) | (separation > 4), torch.inf
        )
        unbound = torch.ones_like(objects, dtype=torch.bool)
        unbound[inv] = False
        same_room = (m.members[m.rows].float() @ m.members[objects].float().T) > 0
        local = same_room & unbound[None] & (separation <= 3)
        costs = torch.where(local, separation, costs).masked_fill(~m.valid[m.rows, None], torch.inf)
        # Pad to the actual scene maximum. Never truncate a crowded room.
        n = int(costs.isfinite().sum(1).max())
        cost, order = costs.topk(n, largest=False)
        ids = objects[order].masked_fill(~cost.isfinite(), -1)
        if not n:
            ids = ids.new_full((len(m.rows), 1), -1)
        # Use a fixed, centred description as an auxiliary semantic target.
        # Neither coordinates nor instance indices enter the inverse condition.
        center = (
            m.descriptions[objects].float().mean(0)
            if n
            else m.descriptions.new_zeros(m.descriptions.size(-1)).float()
        )
        return paths, ids, center


def local_descriptions(m):
    """Average the same distinct instances used during generation and verification."""
    if not hasattr(m.index, "_route_observations"):
        m.index._route_observations = prepare_scene(m)
    ids = m.index._route_observations[1]
    # Avoid materializing [all geometry, busiest room, text dimension].
    weights = (ids >= 0).float()
    values = F.embedding_bag(ids.clamp_min(0), m.descriptions.float(), mode="sum",
                             per_sample_weights=weights)
    return values / weights.sum(1, keepdim=True).clamp_min(1)


@dataclass
class Trace:
    cols: torch.Tensor
    active: torch.Tensor
    headings: torch.Tensor
    motion: torch.Tensor
    landmarks: torch.Tensor
    offsets: torch.Tensor
    seen: torch.Tensor
    center: torch.Tensor


def frame_vector(v, forward):
    # A basic slice gets X/Z without constructing a CPU index tensor and
    # synchronizing the CUDA stream on every observation of every draft.
    horizontal = relative(v[..., :3:2].contiguous(), forward)
    length = v.norm(dim=-1, keepdim=True)
    return torch.cat(
        (horizontal / (1 + length), v[..., 1:2] / (1 + length), length.log1p()), -1
    )


@torch.no_grad()
def trace(m, here, rotation, draft, active):
    """Expand with exact predecessor trees. A repeated slot cannot reset the heading."""
    if not hasattr(m.index, "_route_observations"):
        m.index._route_observations = prepare_scene(m)
    paths, landmarks, center = m.index._route_observations
    source = torch.cat((here[:, None], draft[:, :-1]), 1)
    edges = paths[source, draft].long()
    live = active & (edges[..., 0] >= 0) & (source != draft)
    first, before, mid, prev = edges.clamp_min(0).unbind(-1)
    cols = torch.stack((source, mid, draft), -1)
    valid = torch.stack((live, live & (mid != draft), live), -1)
    xyz = m.xyz[m.rows]
    xz = xyz[:, :3:2].contiguous()
    last = xz[draft] - xz[prev]
    initial = -rotation[:, :3:2, 2].contiguous()
    steps = torch.arange(1, draft.size(1) + 1, device=draft.device)
    moved = live & (last.square().sum(-1) > 1.0e-8)
    recent = torch.where(moved, steps, 0).cummax(1).values
    directions = torch.cat((initial[:, None], last), 1)
    index = F.pad(recent[:, :-1], (1, 0))
    incoming = directions.gather(1, index[..., None].expand(-1, -1, 2))
    tangent = torch.stack((incoming, xz[mid] - xz[before], last), -2)
    heading = F.normalize(tangent, dim=-1, eps=1.0e-6)
    forward = torch.stack((xz[first] - xz[source], xz[draft] - xz[mid], last), -2)
    turning = relative(F.normalize(forward, dim=-1, eps=1.0e-6), heading)
    position = xyz[cols]
    # Arrivals represent the incoming displacement, not a vector to an oracle goal.
    delta = position - xyz[source][..., None, :]
    delta[:, :, 0] = xyz[draft] - xyz[source]
    member = m.members[m.rows[cols]].bool()
    origin = member[:, :, :1]
    known_room = member.any(-1) & origin.any(-1)
    crossing = known_room & ~(member & origin).any(-1)
    motion = torch.cat(
        (
            turning,
            frame_vector(delta, heading),
            known_room[..., None],
            crossing[..., None],
        ),
        -1,
    )
    ids = landmarks[cols]
    seen = (ids >= 0) & valid[..., None]
    objects = ids.clamp_min(0)
    offsets = frame_vector(
        m.xyz[objects] - position[..., None, :], heading[..., None, :]
    )
    return Trace(cols, valid, heading, motion, objects, offsets, seen, center)


def event_targets(m, facts):
    """The nearest local landmark has a signed offset. Missing instances are unknown."""
    known = facts.seen[..., 0]
    raw = m.descriptions[facts.landmarks[..., 0]].float() - facts.center
    identity = F.normalize(raw, dim=-1).masked_fill(~known[..., None], 0.0)
    offset = facts.offsets[..., 0, :].masked_fill(~known[..., None], 0.0)
    return torch.cat((facts.motion, offset, identity), -1)


def reconstruction(output, label, facts, hidden):
    """Normalize over observable targets, including scenes without landmarks."""
    valid = hidden & facts.active
    objects = valid & facts.seen[..., 0]
    y = output.float()
    geometry = F.smooth_l1_loss(y[..., :8], label[..., :8], reduction="none").mean(-1)
    side = F.smooth_l1_loss(y[..., 8:12], label[..., 8:12], reduction="none").mean(-1)
    name = 1 - F.cosine_similarity(y[..., 12:], label[..., 12:], dim=-1)
    return (geometry * valid).sum() / valid.sum().clamp_min(1) + (
        (side + name) * objects
    ).sum() / objects.sum().clamp_min(1)


class AlongRoute(nn.Module):
    """A reads the draft. B also learns ordered state tokens with independent masks."""

    def __init__(self, config, mode):
        super().__init__()
        if mode not in ("A", "B"):
            raise ValueError(mode)
        self.mode = mode
        d = config["model"]["hidden_dim"]
        self.action = nn.Linear(d, DIM)
        self.place = nn.Linear(d, DIM)
        self.object = nn.Linear(d, DIM)
        self.motion = mlp(8, DIM, DIM)
        self.side = mlp(4, DIM, DIM)
        self.slot = nn.Embedding(route_slots(config), DIM)
        self.site = nn.Parameter(torch.randn(SITES, DIM) / DIM**0.5)
        self.text = nn.Linear(d, DIM)
        self.read = Block(DIM, 4, 0.0)
        self.mix = nn.ModuleList(Block(DIM, 4, 0.0) for _ in range(2))
        self.delta = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, d, bias=False))
        self.direction = nn.Linear(DIM, 2, bias=False)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.direction.weight)
        if mode == "B":
            features = 12 + config["model"]["text_dim"]
            self.dynamic = nn.Linear(2 * d + 2, DIM)
            self.unknown = nn.Parameter(torch.randn(DIM) / DIM**0.5)
            self.observe = nn.Linear(features, DIM)
            self.predict = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, features))

    def evidence(self, m, facts, action):
        """Attend separately to individual object instances in the current frame."""
        site = (
            self.place(m.local[m.rows[facts.cols]])
            + self.site
            + self.motion(facts.motion)
        )
        landmark = self.object(m.native[facts.landmarks]) + self.side(facts.offsets)
        # The site itself is an always available key. No fabricated object if all are absent.
        inputs = torch.cat((site[..., None, :], landmark), -2)
        valid = F.pad(facts.seen, (1, 0), value=True)
        ask = site + action[..., None, :]
        features = self.read(
            ask.reshape(-1, 1, DIM), inputs.flatten(0, 2), valid.flatten(0, 2)[:, None]
        )
        return features.view_as(site).masked_fill(~facts.active[..., None], 0.0)

    def couple(self, action, events, active, visible):
        tokens = torch.cat((action, events.flatten(1, 2)), 1)
        mask = torch.cat((active, visible.flatten(1, 2)), 1)
        for layer in self.mix:
            tokens = layer(tokens, visible=mask[:, None])
        return tokens[:, : active.size(1)], tokens[:, active.size(1) :].reshape_as(
            events
        )

    def consequences(self, m, facts, active):
        # No words, no observed event features and no destination labels. The
        # dynamics input is the chosen action with its actual arrival frame.
        start, _, end = m.rows[facts.cols].unbind(-1)
        edge = torch.cat((m.local[start], m.local[end], facts.headings[:, :, 0]), -1)
        action = self.dynamic(edge) + self.slot.weight[: active.size(1)]
        events = action[..., None, :] + self.site + self.unknown
        _, predicted = self.couple(
            action, events, active, active[..., None].expand_as(facts.active)
        )
        return self.predict(predicted)

    def forward(
        self, state, x, scores, tokens, active, owner, keys, draws, task, teaching, *, output_slot=None
    ):
        # Re-open the draft before *each* reveal. The sampled action still uses
        # these exact corrected logits in both policy gradients and deployment.
        m = state.map_memory
        draft = torch.where(tokens >= 0, tokens, scores.detach().argmax(-1))
        facts = trace(m, state.here[owner], state.rotation[owner], draft, active)
        action = self.action(x) + self.slot.weight[: x.size(1)]
        action = self.read(action, self.text(task), state.valid[owner, None])
        events = self.evidence(m, facts, action)
        visible = facts.active
        if self.mode == "B":
            latent = self.unknown
            if teaching is not None:
                # Auxiliary inverse task only. The ordinary policy forward never
                # receives these observations, including when computing its loss.
                latent = torch.where(
                    teaching["mask"][..., None],
                    self.unknown,
                    self.observe(teaching["label"]),
                )
            events = events + latent + self.site + action[..., None, :]
            visible = active[..., None].expand_as(facts.active)
        refined, future = self.couple(action, events, active, visible)
        if self.training:
            if teaching is None:
                state.draft_facts = facts
                if self.mode == "B":
                    state.predicted_events = self.predict(future)
            else:
                teaching["prediction"] = self.predict(future)
        query = self.delta(refined).reshape(len(keys), draws * tokens.size(1), -1)
        adjustment = (
            torch.bmm(query, keys.transpose(1, 2)).float() / query.size(-1) ** 0.5
        )
        # All slots interact above. Only the final pointwise displacement
        # field may be restricted to the one slot consumed by the sampler.
        # Keep the GEMM shapes unchanged so BF16 draws are reproducible.
        adjustment = adjustment.reshape_as(scores)
        keep = slice(None) if output_slot is None else slice(output_slot, output_slot+1)
        # Relative to this leg's predicted departure, including after a turn.
        # Learn the preference from language. Never hard-code a turn label.
        forward = facts.headings[:, keep, 0]
        right = torch.stack((-forward[..., 1], forward[..., 0]), -1)
        along, across = self.direction(refined)[:, keep].float().unbind(-1)
        vector = along[..., None] * forward + across[..., None] * right
        xy = m.xyz[m.rows][:, :3:2].contiguous()
        origin = xy[facts.cols[:, keep, 0]]
        dx = xy[:, 0] - origin[..., 0, None]
        dz = xy[:, 1] - origin[..., 1, None]
        directional = (
            dx * vector[..., 0, None] + dz * vector[..., 1, None]
        ) * torch.rsqrt(1 + dx.square() + dz.square())
        return scores[:, keep] + adjustment[:, keep] + directional

    def supervision(self, generator, state, targets, choices, audit):
        """Use expert experiences only in B's auxiliary tasks, never for sampling."""
        from keypoint_diffusion import corrupt
        from keypoint_plan import plan_losses

        if self.mode == "A" and not audit:
            return None, {}
        m = state.map_memory
        valid = targets >= 0
        expected = trace(m, state.here, state.rotation, targets.clamp_min(0), valid)
        draft = state.draft_facts
        evidence = {}
        if audit:
            verify(m, state.here, targets, expected)
            evidence = {
                "expert_events": int(expected.active.sum()),
                "draft_events": int(draft.active.sum()),
                "nearby": int(expected.seen[..., 0].sum()),
                "changes": int(
                    (expected.motion[..., 7].bool() & expected.active).sum()
                ),
            }
        if self.mode == "A":
            return None, evidence
        lengths = valid.sum(1)
        owner = torch.arange(len(targets), device=targets.device)
        label = event_targets(m, expected)
        # Joint generation from corrupted actions with *all* events unknown.
        joint = 0.5 * sum(
            reconstruction(
                state.predicted_events[k::2], label, expected, expected.active
            )
            for k in (0, 1)
        )
        noisy, hidden = corrupt(targets, lengths)
        # Independent noise for the state stream. Only relative and semantic facts.
        hide = torch.rand_like(expected.active, dtype=torch.float) < torch.rand(
            (len(targets), 1, 1), device=targets.device
        )
        teaching = {"label": label, "mask": hide | ~expected.active}
        inverse_scores = generator(
            state, noisy, lengths, owner, keys=state.keys, teaching=teaching
        )
        exact, spatial, _ = plan_losses(
            inverse_scores, targets, choices, hidden[:, None]
        )
        inverse = 0.5 * (exact + spatial).mean()
        masked = reconstruction(teaching["prediction"], label, expected, hide)
        # The expert and the on-model drafts get their *own* physical targets.
        direct = reconstruction(
            self.consequences(m, expected, valid), label, expected, expected.active
        )
        off = reconstruction(
            self.consequences(m, draft, valid.repeat_interleave(2, 0)),
            event_targets(m, draft),
            draft,
            draft.active,
        )
        total = AUX_WEIGHT * (joint + masked + inverse + direct + off) / 5
        if audit:
            evidence.update(
                hidden_events=int((hide & expected.active).sum()),
                observed_events=int((~hide & expected.active).sum()),
                losses=[
                    float(z.detach()) for z in (joint, masked, inverse, direct, off)
                ],
                weighted=float(total.detach()),
            )
        return total, evidence


def verify(m, here, targets, facts):
    """Check actual minibatch observations against separate executor expansions."""
    records = facts.cols.tolist()
    for row, (start, plan) in enumerate(
        zip(here.tolist(), targets.tolist(), strict=True)
    ):
        for j, end in enumerate(plan):
            if end < 0:
                break
            index = m.index
            path = index.path(int(index.rows[start]), int(index.rows[end]))
            middle = index.column[path[(len(path) - 1) // 2]]
            if records[row][j] != [start, middle, end]:
                raise ValueError("Experience does not match executed route")
            start = end
