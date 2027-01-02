"""Train-only phrase localization with the deployed navigable-site vocabulary."""

from collections import defaultdict

import numpy as np
import torch


class SiteTargets:
    """Translate map rows into the physical columns consumed by the policy."""

    def __init__(self, memory):
        self.index = memory.index
        self.reachable = {}
        links = defaultdict(set)
        for u, p in memory.links[:, memory.link_features[:, -1].bool()].T.tolist():
            links[u].add(int(self.index.column[p]))
        regions = memory.regions.tolist()
        for u, j in memory.members.nonzero().tolist():
            if u in self.index.column:
                links[regions[j]].add(int(self.index.column[u]))
        self.approaches = {k: sorted(v) for k, v in links.items()}

    def attach(self, row):
        # Only actual training starts need directed reachability. Reuse each
        # start's existing executor tree instead of solving every node pair.
        start = row["route"][0]
        if start not in self.reachable:
            self.reachable[start] = np.isfinite(self.index.tree(start)[0])
        reachable = self.reachable[start]
        for cue in row["cues"]:
            if cue["kind"] in ("motion", "place"):
                sites = {int(self.index.column[v]) for v in cue["positive"]}
            elif cue["kind"] in ("object", "structure", "room"):
                sites = {x for v in cue["positive"] for x in self.approaches[v]}
            else:
                raise ValueError("Unknown cue type")
            cols = sorted(x for x in sites if reachable[x])
            if not cols:
                raise ValueError("Map label has no approach in the starting component")
            cue["sites"] = cols


def location_pairs(rows):
    """For each phrase choose a disjoint alternative of the same role from the same command."""
    rivals = []
    offset = 0
    for row in rows:
        cues = row["cues"]
        for j, cue in enumerate(cues):
            options = [
                i
                for i, other in enumerate(cues)
                if other["kind"] == cue["kind"]
                and other["name"] != cue["name"]
                and set(other["positions"]).isdisjoint(cue["positions"])
                and set(other["sites"]).isdisjoint(cue["sites"])
            ]
            rivals.append(
                offset
                + (max(options, key=lambda i: abs(cues[i]["step"] - cue["step"])) if options else j)
            )
        offset += len(cues)
    return rivals


def localize(model, state, rows, *, audit=False):
    """Ask each contextual phrase to point on the same map as the goal decoder.

    Only token positions enter the forward pass. The labelled site indices are
    loss targets. The deployment inputs, route length and goal stay unchanged.
    """
    records = [(i, c) for i, row in enumerate(rows) for c in row["cues"]]
    if not records:
        return state.task.new_zeros(()), []
    owner, phrases = zip(*records, strict=True)
    device = state.task.device

    def pad(field):
        width = max(len(c[field]) for c in phrases)
        return torch.tensor([c[field] + [-1] * (width - len(c[field])) for c in phrases], device=device)

    who = torch.tensor(owner, device=device)
    words = pad("positions")
    valid = words >= 0
    text = state.task[who[:, None], words.clamp_min(0)]
    phrase = (text.float() * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
    # Dense batch of queries, with a single copy of the map per instruction.
    indices = torch.tensor([j for row in rows for j in range(len(row["cues"]))], device=device)
    width = max(len(row["cues"]) for row in rows)
    query = model.navigation.query(phrase)
    packed = query.new_zeros((len(rows), width, query.shape[-1]))
    packed[who, indices] = query
    scores = (
        torch.bmm(packed, state.keys.transpose(1, 2))[who, indices].float() / query.shape[-1] ** 0.5
    )
    scores = scores.masked_fill(~state.reachable[who], -torch.inf)
    sites = pad("sites")
    prob = scores.log_softmax(-1)
    picked = prob.gather(1, sites.clamp_min(0)).masked_fill(sites < 0, -torch.inf)
    logp = picked.logsumexp(1)
    weights = logp.new_tensor([p["weight"] for p in phrases])
    loss = -(weights * logp).sum() / len(rows)
    rivals = location_pairs(rows)
    rid = torch.tensor(rivals, device=device)
    eligible = rid != torch.arange(len(records), device=device)
    rival = prob[rid].gather(1, sites.clamp_min(0)).masked_fill(sites < 0, -torch.inf).logsumexp(1)
    # Can a different phrase from the same command explain this site equally well?
    contrast = torch.nn.functional.softplus(rival - logp)
    # The trainer multiplies the joint term by 0.25. Assignments between
    # disjoint sites then have unit weight before the per-command averaging.
    loss = loss + 4.0 * (weights * eligible * contrast).sum() / len(rows)
    proof = []
    if audit:
        if not torch.isfinite(loss) or not torch.isfinite(picked[sites >= 0]).all():
            raise ValueError("Invalid or unreachable location supervision")
        for j, ((i, c), site, mass, alt) in enumerate(
            zip(
                records,
                prob.argmax(1).tolist(),
                logp.exp().detach().tolist(),
                rival.exp().detach().tolist(),
                strict=True,
            )
        ):
            contrast_with = phrases[rivals[j]]["span"] if j != rivals[j] else None
            proof.append(
                dict(
                    row=i,
                    **c,
                    preferred_site=site,
                    mass=mass,
                    contrast_with=contrast_with,
                    rival_mass=alt,
                )
            )
    return loss, proof
