"""Region-aware retrieval of learned subgoals, with no path scoring network."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from cognitive_vln.map_policy.history import History
from cognitive_vln.map_policy.reader import MapAdapters, Reader, mlp


@dataclass
class Encoded:
    memory: object
    directory: object
    blocks: torch.Tensor
    sizes: torch.Tensor


@dataclass
class Prediction:
    encoded: Encoded
    state: torch.Tensor
    current: torch.Tensor
    history: torch.Tensor
    goal: torch.Tensor
    block: torch.Tensor
    stop: torch.Tensor


def masked_logprob(logits, mask):
    # An isolated position has no GO action. Empty rows never contribute to loss.
    values = logits.float().masked_fill(~mask, -torch.inf)
    return (
        values.masked_fill(~mask.any(1, keepdim=True), 0)
        .log_softmax(1)
        .masked_fill(~mask, -torch.inf)
    )


class Pointer(nn.Module):
    """Shared semantic and egocentric matching for groups and exact landing points."""

    def __init__(self, d, h, p):
        super().__init__()
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h))
        self.relative = mlp(9, h, h, 0.0)
        self.score = mlp(3 * h, h, 1, p)

    def forward(self, query, keys, xyz, position, rotation, visited):
        delta = ((xyz - position[:, None]) @ rotation).float()
        dist = delta.norm(dim=-1, keepdim=True)
        geo = torch.cat(
            [
                delta / (1 + dist),
                F.normalize(delta, dim=-1),
                dist.log1p(),
                (-dist).exp(),
                visited[..., None].float().log1p(),
            ],
            -1,
        )
        q = self.query(query)[:, None]
        item = self.key(keys) + self.relative(geo)
        return (
            self.score(torch.cat([q.expand_as(item), item, q * item], -1))
            .squeeze(-1)
            .float()
        )


class KeypointPolicy(nn.Module):
    def __init__(self, c):
        super().__init__()
        from cognitive_vln.map_policy.joint import SemanticGraph

        model = c["model"]
        d, h, p = model["hidden_dim"], model["action_dim"], model["dropout"]
        self.shortlist = c["candidates"]["shortlist"]
        self.maps = MapAdapters(d, p)
        self.semantic = SemanticGraph(d, h, p)
        self.history = History(model, c["history"])
        self.reader = Reader(model)
        self.pool = nn.Sequential(nn.LayerNorm(2 * d), mlp(2 * d, d, d, p))
        self.weight = nn.Linear(d, 1)
        self.pointer = Pointer(d, h, p)
        self.destination = nn.Linear(d, d)
        self.fusion = nn.Sequential(nn.LayerNorm(3 * d), mlp(3 * d, d, d, p))
        self.stop = mlp(d, h, 1, p)

    def groups(self):
        r = self.reader
        return {
            "language": (r.language,),
            "map": (self.maps, self.semantic),
            "history": (self.history,),
            "query": (r.pose, r.query, r.kind_embedding, r.approach, r.fuse, r.norm),
            **{f"round_{i}": (layer,) for i, layer in enumerate(r.rounds, 1)},
            "directory": (self.pool, self.weight),
            "pointer": (self.pointer,),
            "goal": (self.destination, self.fusion),
            "stop": (self.stop,),
        }

    def parameter_counts(self):
        counts = {
            k: sum(p.numel() for module in group for p in module.parameters())
            for k, group in self.groups().items()
        }
        if sum(counts.values()) != sum(p.numel() for p in self.parameters()):
            raise ValueError("Incomplete policy parameter audit")
        return {"total": sum(counts.values()), "modules": counts}

    def encode(self, m):
        """Cached for the life of a deployment map. Recomputed every gradient update."""
        m, _ = self.semantic(self.maps(m), self.reader.language.adapter)
        rows = m.rows.clamp_min(0)
        valid = m.rows >= 0
        size = valid.sum(1)
        weights = (
            self.weight(m.local)
            .squeeze(-1)[rows]
            .float()
            .masked_fill(~valid, -torch.inf)
            .softmax(1)
        )
        pooled = (weights[..., None] * m.local[rows]).sum(1)
        region = m.local[m.regions]
        # An unassigned geometry block receives no artificial region embedding.
        extended = F.pad(region, (0, 0, 0, 1))
        blocks = pooled + self.pool(torch.cat([pooled, extended[m.owner]], 1))
        center = (valid[..., None] * m.xyz[rows]).sum(1) / size[:, None]
        xyz = torch.cat([center, m.xyz[m.regions]])
        region_rows = torch.arange(len(region), device=xyz.device) + len(size)
        linked = torch.zeros(len(m.ids), device=xyz.device, dtype=torch.bool)
        linked[m.links[1, m.link_features[:, -1].bool()]] = True
        directory = SimpleNamespace(
            ids=range(len(xyz)),
            local=torch.cat([blocks, region]),
            kind=torch.cat([m.kind[rows[:, 0]], m.kind[m.regions]]),
            approach=torch.cat([(linked[rows] & valid).any(1), linked[m.regions]]),
            topology=m.topology,
            regions=region_rows,
            xyz=xyz,
            valid=torch.cat(
                [torch.ones_like(size, dtype=torch.bool), m.valid[m.regions]]
            ),
        )
        return Encoded(m, directory, blocks, size)

    def forward(self, encoded, x, previous=None):
        m = encoded.memory
        prefix, history = self.history(x, m, previous)
        idx = x["episode"], x["step"]
        h = prefix[idx]
        current = x["anchors"][idx]
        task = self.reader.ask(h, x["rotation"], x["words"], x["mask"], x["episode"])
        z, _ = self.reader(encoded.directory, task, x["position"], x["rotation"])
        z = z[:, 0]
        args = (
            encoded.blocks,
            encoded.directory.xyz[: len(encoded.blocks)],
            x["position"],
            x["rotation"],
            x["block_visits"],
        )
        # Uniform point prior prevents a bias toward singleton blocks.
        goal = self.pointer(self.destination(z), *args) + encoded.sizes.float().log()
        goal = goal.masked_fill(~x["reachable"], -torch.inf)
        context = goal.softmax(1) @ encoded.blocks
        state = z + self.fusion(torch.cat([z, m.local[current], context], -1))
        sizes = (
            encoded.sizes[None]
            - (
                x["current_block"][:, None]
                == torch.arange(len(encoded.sizes), device=z.device)
            ).long()
        )
        logits = self.pointer(state, *args) + sizes.clamp_min(1).float().log()
        block = masked_logprob(logits, x["available"])
        stop = self.stop(state).squeeze(-1).float()
        return Prediction(encoded, state, current, history, goal, block, stop)

    def points(self, y, x, query, block):
        m = y.encoded.memory
        ids = m.rows[block]
        keep = (ids >= 0) & (ids != y.current[query, None])
        rows = ids.clamp_min(0)
        visits = (x["visited"][query, None, :] == ids[:, :, None]).sum(-1)
        logits = self.pointer(
            y.state[query],
            m.local[rows],
            m.xyz[rows],
            x["position"][query],
            x["rotation"][query],
            visits,
        )
        return masked_logprob(logits, keep)

    def choose(self, y, x):
        """Only expand the most promising blocks. STOP competes with moving as a whole."""
        k = min(self.shortlist, y.block.shape[1])
        top, blocks = y.block.topk(k, 1)
        query = torch.arange(len(blocks), device=blocks.device).repeat_interleave(k)
        conditional = self.points(y, x, query, blocks.flatten()).reshape(
            len(blocks), k, -1
        )
        joint = (top[:, :, None] + conditional).flatten(1)
        ids = y.encoded.memory.rows[blocks].flatten(1)
        # Subtracting the same best movement score preserves the ordering of
        # destinations and makes the binary STOP-vs-GO log odds explicit.
        relative = joint - joint.amax(1, keepdim=True).nan_to_num(neginf=0.0)
        return ids, relative, blocks
