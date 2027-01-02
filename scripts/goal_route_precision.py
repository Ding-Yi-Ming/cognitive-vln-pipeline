"""Train the actual stop choice, independently of the official scoring radius."""

import math
from collections import Counter

import torch
from prepare_goal_precision import TRAIN_SUCCESS_M
from torch.nn import functional as F


@torch.inference_mode(False)
@torch.no_grad()
def supervised_geometry(memory, radius):
    """Share only fixed graph geometry across supervised batches of one building."""
    from keypoint_world import prepare_scene

    index = memory.index
    key = (memory.xyz.device, radius)
    if getattr(index, "_stop_window", None) != key:
        missing = not hasattr(index, "_route_observations")
        tables = index.distances(events=missing)
        if missing:
            index._route_observations = prepare_scene(memory, tables=tables)
        index._stop_neighbors = torch.as_tensor(
            tables[0] < radius, device=memory.xyz.device, dtype=torch.float32
        )
        index._stop_window = key
    return index._stop_neighbors


def stop_competition(scores, sites, nearby, *, audit=False):
    """Compare the best accepted action and strongest miss at each teacher pose.

    The neighbourhood maps the raw predicted distribution to deployed action
    scores. It never expands the positive set, which uses surface distance to
    the original human goal. No route labels participate in choosing a stop.
    """
    with torch.autocast(scores.device.type, enabled=False):
        raw = scores.float()
        legal = raw.isfinite()
        mass = (raw.softmax(-1) @ nearby.T).masked_fill(~legal, -torch.inf)
        # Keep ties consistent with destination_choice, including isolated nodes.
        contenders = mass == mass.amax(1, keepdim=True)
        winner = raw.masked_fill(~contenders, -torch.inf).argmax(1)
        accepted = torch.zeros_like(raw, dtype=torch.long)
        accepted.scatter_add_(1, sites.clamp_min(0), (sites >= 0).long())
        accepted = accepted.bool() & legal
        # Log probabilities make the score invariant to an additive logit shift.
        action = mass.clamp_min(1.0e-30).log().masked_fill(~legal, -torch.inf)
        correct = action.masked_fill(~accepted, -torch.inf).amax(1)
        incorrect = action.masked_fill(accepted, -torch.inf).amax(1)
        # If two nearby stops cover identical nodes, their masses have identical
        # gradients. Deployment then compares the individual logits instead.
        best_hit = raw.masked_fill(~(contenders & accepted), -torch.inf).amax(1)
        best_miss = raw.masked_fill(~contenders | accepted, -torch.inf).amax(1)
        tied = best_hit.isfinite() & best_miss.isfinite()
        loss = F.softplus(torch.where(tied, best_miss - best_hit, incorrect - correct))
    proof = {}
    if audit:
        if not accepted.any(1).all() or not torch.isfinite(loss).all():
            raise ValueError("Missing reachable precise stop at a supervised pose")
        ok = accepted.gather(1, winner[:, None]).flatten()
        proof = dict(chosen=winner.tolist(), hit=ok.tolist(), loss=loss.detach().tolist())
    return loss, proof


def split_pointer(model, opt):
    """Reuse Adam moments while doubling only the shared spatial query/key LR."""
    policy = next(g for g in opt.param_groups if g["name"] == "policy")
    head = {
        p
        for module in (model.navigation.query, model.navigation.key)
        for p in module.parameters()
        if p.requires_grad
    }
    group = next((g for g in opt.param_groups if g["name"] == "pointer"), None)
    if group is None:
        params = [p for p in policy["params"] if p in head]
        if not head or set(params) != head:
            raise ValueError("Spatial projections missing from policy optimizer")
        policy["params"] = [p for p in policy["params"] if p not in head]
        opt.add_param_group(dict(policy, name="pointer", params=params, lr=2 * policy["lr"]))
    elif set(group["params"]) != head or group["lr"] != 2 * policy["lr"]:
        raise ValueError("Mismatched spatial optimizer group")


def load_optimizer(model, opt, state):
    """Restore either the previous layout or the split layout without resetting Adam."""
    if any(g["name"] == "pointer" for g in state["param_groups"]):
        split_pointer(model, opt)
    opt.load_state_dict(state)
    split_pointer(model, opt)


def tighten_auxiliary(sources):
    """Narrow only verified auxiliary labels. Never fabricate a stop for a noun.

    ScaleVLN has a discrete destination. A verified segment ends at its
    aligned intermediate landmark. Object-only instructions do not have a
    human navigation goal and use their own measured approach distances.
    """
    inventory = {}
    for name, (scenes, _) in sources.items():
        counts = Counter()
        for scene, rows in list(scenes.items()):
            for key, row in list(rows.items()):
                before = row["stops"]
                counts["original"] += 1
                counts["original_sites"] += len(before)
                if name == "scale":
                    keep = [row["route"][-1]]
                elif name == "segment":
                    keep = [row["target"]] if 0 <= row["error"] < TRAIN_SUCCESS_M else []
                elif name == "reverie":
                    distances = {p["row"]: p["object_range_m"] for p in row["points"]}
                    keep = [v for v in before if 0 <= distances[v] < TRAIN_SUCCESS_M]
                else:
                    raise ValueError("Unverified source of precision training")
                if not keep:
                    del rows[key]
                    counts["no_verified_site"] += 1
                    continue
                if not set(keep) <= set(before):
                    raise ValueError("Requested target outside the original verified sites")
                rows[key] = dict(row, stops=keep)
                counts["retained"] += 1
                counts["sites"] += len(keep)
            if not rows:
                del scenes[scene]
        if not scenes:
            raise ValueError(f"No usable precision targets for {name}")
        inventory[name] = dict(counts)
    return inventory


def precision_counts(rows):
    """Diagnostic only. Invalid or missing terminal distances are failures."""
    total = hits = unavailable = 0
    for row in rows:
        total += 1
        d = row["metrics"]["ne"]
        if d is None or not math.isfinite(d):
            unavailable += 1
        elif d < 0:
            raise ValueError("Invalid terminal distance")
        elif d < TRAIN_SUCCESS_M:
            hits += 1
    return dict(n=total, hits=hits, unavailable=unavailable, radius_m=TRAIN_SUCCESS_M)
