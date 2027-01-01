"""Training-only paired rollouts to identify competing room summaries."""

from dataclasses import replace
from math import isfinite
from pathlib import Path

import torch
from torch.nn import functional as F

from cognitive_vln.map_policy.memory_adapter import text_table
from cognitive_vln.static_map.text import encode as embed
from keypoint_grpo import point_logits


def without_inventory(text):
    """Keep the room name, label and node type verbatim."""
    fields = text.splitlines()
    if not fields or fields[0] != "Node type: region." or not any(
            line.startswith("Label: ") for line in fields):
        raise ValueError("Missing room label")
    if any(not line.startswith(("Category: ", "Label: ", "Features: ")) for line in fields[1:]):
        raise ValueError("Unrecognized room field")
    return "\n".join(line for line in fields if not line.startswith("Features: "))


def training_views(cfg, maps, split):
    """Construct text replacements only for audited training buildings."""
    if set(maps) != set(split["train"]) or set(maps).intersection(split["val_unseen"]):
        raise ValueError("Expected training maps only")
    folder = Path(cfg["data"]["map_text"])
    index, vectors = text_table(str(folder))
    table = {text: i for i, text in enumerate(index["texts"])}
    edits, unseen = {}, set()
    for scene, memory in maps.items():
        entry = index["rows"][scene]
        if memory.ids != entry["ids"]:
            raise ValueError("Misaligned map text IDs")
        ids = entry["text_index"]
        rows = memory.regions.tolist()
        if not torch.equal(memory.descriptions[rows].float().cpu(), vectors[ids[rows]]):
            raise ValueError("Misaligned room descriptions")
        changes = {}
        for row in rows:
            old = index["texts"][int(ids[row])]
            new = without_inventory(old)
            if new != old:
                changes[row] = new
                if new not in table:
                    unseen.add(new)
        edits[scene] = changes

    if unseen:
        metadata = torch.load(folder / "neobert.pt", map_location="cpu", weights_only=True)["metadata"]
        texts = sorted(unseen)
        batch, info = embed("neobert", texts, Path(cfg["data"]["text_root"]).parent, "cuda")
        if any(info[k] != metadata[k] for k in ("checkpoint", "revision", "frozen", "pooling")):
            raise ValueError("Room vectors use a different encoder")
        table.update({text: len(vectors) + i for i, text in enumerate(texts)})
        vectors = torch.cat((vectors, batch.float()))
    return {scene: (list(changes), vectors[[table[t] for t in changes.values()]])
            for scene, changes in edits.items()}


def room_view(memory, edits):
    rows, values = edits
    if not set(rows).issubset(memory.regions.tolist()) or len(rows) != len(set(rows)):
        raise ValueError("Expected distinct region rows")
    descriptions = memory.descriptions.clone()
    descriptions[rows] = values.to(descriptions)
    if not torch.isfinite(descriptions).all():
        raise ValueError("Invalid room vectors")
    return replace(memory, descriptions=descriptions)


def score_gap(logits, good):
    """Winning legal stop against the strongest error, without fixing a unique answer."""
    best = logits.masked_fill(~good, -torch.inf).amax(1)
    rival = logits.masked_fill(good, -torch.inf).amax(1)
    return best - rival


def departure_gaps(state, sites, nearby):
    """Read after the trajectory is fixed. Never give a goal mask to the planner."""
    raw = state.destination.masked_fill(~state.reachable, -torch.inf)
    final = torch.ones(len(raw), device=raw.device, dtype=torch.bool)
    logits = point_logits(raw, final, nearby)
    hits = torch.zeros_like(logits, dtype=torch.int32)
    hits.scatter_add_(1, sites.clamp_min(0), (sites >= 0).int())
    good = hits.bool() & logits.isfinite()
    if not good.any(1).all():
        raise ValueError("Unreachable training goal")
    gap = score_gap(logits, good)
    # All reachable sites can be acceptable on very small components.
    return gap.masked_fill(~(logits.isfinite() & ~good).any(1), 0.).tolist()


def contrast(full, reduced, stops):
    """Take a confidence target only from an actual successful first and last choice."""
    def grade(trace):
        first = trace["departure_candidates"][0] in stops
        last = trace["end"] in stops
        margin = trace["stop_gap"]
        if (not isfinite(margin) or last != trace["success"] or (first and margin < -1e-5)
                or (not first and margin > 1e-5)):
            raise ValueError("Inconsistent departure or terminal outcome")
        return first, last

    if any(full[k] != reduced[k] for k in ("scene", "source", "start")):
        raise ValueError("Mismatched room comparison")
    original = grade(full)
    alternate = grade(reduced)
    if original == (False, False) and alternate == (True, True):
        return "repair", reduced["stop_gap"]
    if original == (True, True) and alternate == (False, False):
        return "protect", full["stop_gap"]
    return None


def room_preference(logits, good, comparisons, *, audit):
    """A successful view supplies a floor, not a unique point or a new reward.

    Only the original full-map policy is updated. Once any valid stop beats
    the strongest rival by at least the recorded margin, the term vanishes.
    """
    if len(comparisons) != len(logits):
        raise ValueError("Unmatched departure traces")
    selected = [i for i, value in enumerate(comparisons) if value is not None]
    rows = torch.tensor(selected, device=logits.device, dtype=torch.long)
    modes = [comparisons[i][0] for i in selected]
    margins = [comparisons[i][1] for i in selected]
    if any(m not in ("repair", "protect") for m in modes) or any(
            not isfinite(g) or g < -1e-5 for g in margins):
        raise ValueError("Invalid room evidence")
    floor = logits.new_tensor(margins).clamp_min(0.)
    local = logits[rows]
    gap = score_gap(local, good[rows])
    cost = F.relu(F.softplus(-gap) - F.softplus(-floor))
    loss = logits.new_zeros(len(logits)).index_copy(0, rows, cost)
    repair = torch.tensor([m == "repair" for m in modes], device=rows.device, dtype=torch.bool)
    counts = dict(room_repairs=repair, room_protected=~repair,
                  repair_updates=repair & (cost > 0), protection_updates=~repair & (cost > 0))
    proof = {}
    if audit:
        if not torch.isfinite(gap).all():
            raise ValueError("No legal pair of competing stops")
        grad, = torch.autograd.grad(loss.sum(), local, retain_graph=True)
        valid = good[rows]
        if (not grad.isfinite().all() or (grad[valid] > 0).any() or (grad[~valid] < 0).any()
                or grad[~local.isfinite()].count_nonzero() or grad[cost == 0].count_nonzero()):
            raise ValueError("Invalid stop preference gradient")
        proof = dict(rows=selected, roles=modes, floor=floor.tolist(), gap=gap.tolist(),
                     cost=cost.tolist(), valid_grad=grad.masked_fill(~valid, 0.).sum(1).tolist())
    return loss, counts, proof
