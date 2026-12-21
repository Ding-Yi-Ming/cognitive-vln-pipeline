import math

import torch
from torch import nn

from .language import Language


def mlp(a, d, out, drop):
    return nn.Sequential(
        nn.Linear(a, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, out)
    )


def relative(xyz, position, rotation, valid):
    delta = (xyz[None] - position[:, None]) @ rotation
    delta = delta.float() * valid[None, :, None]
    dist = delta.norm(dim=-1, keepdim=True)
    return torch.cat(
        [
            delta / (1 + dist),
            torch.log1p(dist),
            torch.exp(-dist),
            valid[None, :, None].expand(len(position), -1, -1),
        ],
        -1,
    ), dist[..., 0]


class Reader(nn.Module):
    def __init__(self, m):
        super().__init__()
        d, p = m["hidden_dim"], m["dropout"]
        self.chunk = m["chunk"]
        self.near = m["near_m"]
        self.pose = nn.Linear(9, d)
        self.language = Language(m)
        self.query = nn.Sequential(mlp(d * 3, d, d, p), nn.LayerNorm(d))
        self.region = mlp(512 + 6 + 6, d, d, p)
        self.rkey = nn.Linear(d, d)
        self.rval = nn.Linear(d, d)
        self.kind_embedding = nn.Embedding(5, d)
        self.local = nn.Linear(256, d)
        self.approach = nn.Linear(1, d, bias=False)
        self.keys = nn.Linear(d, d)
        self.values = nn.Linear(d, d)
        self.spatial = mlp(6, 32, 16, 0.0)
        self.question = nn.Linear(2 * d, 3 * (d + 16))
        self.mix = nn.Linear(d + 16, d)
        self.skip = nn.Linear(d, d)
        self.fuse = mlp(5 * d, 2 * d, d, p)
        self.norm = nn.LayerNorm(d)

    def ask(self, h, rotation, words, mask, episode):
        pose = self.pose(rotation.flatten(1))
        language = self.language(h + pose, words, mask, episode)
        return self.query(torch.cat([language, h, pose], -1))

    def forward(self, m, q, position, rotation, current, visits):
        b, d = q.shape
        r = m.regions
        geo, _ = relative(m.xyz[r], position, rotation, m.valid[r])
        fixed = torch.cat([m.content, m.topology, m.flags], -1)
        rooms = self.region(
            torch.cat(
                [
                    fixed.expand(b, -1, -1),
                    geo,
                    current[:, :, None],
                    visits.log1p()[:, :, None],
                ],
                -1,
            )
        )
        scores = (self.rkey(rooms) * q[:, None]).float().sum(-1) / math.sqrt(d)
        alpha = scores.softmax(-1)
        context = (alpha[:, None] @ self.rval(rooms)).squeeze(1)

        # Three queries share keys. Accumulate unnormalized moments with a
        # running maximum so arbitrary chunk sizes give exact global softmax.
        questions = self.question(torch.cat([q, context], -1)).view(b, 3, d + 16)
        maximum = position.new_full((b, 3, 1), -torch.inf)
        denom = position.new_zeros((b, 3, 1))
        moment = position.new_zeros((b, 3, d + 16))
        for start in range(0, len(m.local), self.chunk):
            sl = slice(start, start + self.chunk)
            geo, dist = relative(m.xyz[sl], position, rotation, m.valid[sl])
            spatial = self.spatial(geo)
            node = (
                self.local(m.local[sl])
                + self.kind_embedding(m.kind[sl])
                + self.approach(m.approach[sl, None].float())
            )
            raw = questions[:, :, :d] @ self.keys(node).T + questions[
                :, :, d:
            ] @ spatial.transpose(1, 2)
            weights = alpha @ m.membership[sl].T
            nearby = (current.float() @ m.membership[sl].T > 0) | (
                (dist <= self.near) & m.valid[sl]
            )
            local = (m.kind[sl] != 2).expand(b, -1)
            keep = torch.stack([nearby & local, local, m.passage[sl].expand(b, -1)], 1)
            bias = torch.log(weights.float() + 0.01)
            score = raw.float() / math.sqrt(d) + torch.stack(
                [torch.zeros_like(bias), bias, bias], 1
            )
            score = score.masked_fill(~keep, -torch.inf)
            peak = torch.maximum(maximum, score.amax(-1, keepdim=True)).detach()
            origin = peak.masked_fill(peak.isneginf(), 0.0)
            rescale = (maximum - origin).exp()
            w = (score - origin).exp()
            values = self.values(node)
            with torch.autocast(q.device.type, enabled=False):
                update = torch.cat([w @ values.float(), w @ spatial.float()], -1)
            moment = moment * rescale + update
            denom = denom * rescale + w.sum(-1, keepdim=True)
            maximum = peak
        channels = self.mix(moment / denom.clamp_min(1)).masked_fill(denom == 0, 0)
        z = self.norm(
            self.skip(q) + self.fuse(torch.cat([q, context, channels.flatten(1)], -1))
        )
        return z[:, None], dict(
            region_scores=scores, region_weights=alpha, read_nodes=len(m.local)
        )
