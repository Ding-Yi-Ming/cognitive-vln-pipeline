"""Route-language supervision on the existing map read and waypoint scores.

The training trace supplies targets only. None of the extracted metadata is
fed to the policy, its language encoder, rollout or official evaluation.
"""

import json
from collections import Counter, defaultdict

import torch
from goal_route_dagger import contrast_loss
from goal_route_locations import SiteTargets
from prepare_goal_precision import fingerprint


def positions(text, offsets, span):
    """Map a raw character span to full-token indices, allowing whitespace gaps."""
    a, b = span
    if not 0 <= a < b <= len(text):
        raise ValueError("Invalid evidence span")
    pos = [j for j, (lo, hi) in enumerate(offsets) if lo < b and hi > a]
    if not pos or pos[0] == 0 or pos[-1] >= len(offsets) - 1:
        return []
    prev = a
    for j in pos:
        lo, hi = offsets[j]
        if lo < a or hi > b or lo < prev or text[prev:lo].strip():
            return []
        prev = hi
    return [] if text[prev:b].strip() else pos


def alternatives(record, limit):
    yes, no = record["positive"], record["negative"]
    if (
        not yes
        or not no
        or min(yes + no) < 0
        or max(yes + no) >= limit
        or len(set(yes + no)) != len(yes) + len(no)
    ):
        raise ValueError("Invalid competing map sites")


def validate_decision(plan, row, index):
    """A score column need not have the same index as the map token."""
    q = plan["step"]
    alternatives(plan, len(index.rows))
    if not 0 <= q < len(row["labels"]) or plan["kind"] != (
        "goal" if q == len(row["labels"]) - 1 else "leg"
    ):
        raise ValueError("Wrong waypoint head")
    allowed = set(row["choices"][q])
    if plan["kind"] == "goal":
        allowed = {int(index.column[x]) for x in row["stops"]}
    if (
        not set(plan["positive"]) <= allowed
        or row["labels"][q] not in plan["positive"]
        or not allowed.isdisjoint(plan["negative"])
    ):
        raise ValueError("Policy contrast contradicts the demonstrated choices")


def attach_row(row, label, ids, mapping, index, size):
    if label["offsets"] != row["offsets"]:
        raise ValueError("Route or waypoint boundaries changed")
    cues, plans = [], []
    matched = set()
    dropped = 0
    for cue in label["cues"]:
        alternatives(cue, size)
        p = positions(row["text"], mapping, cue["span"])
        if "bearing" in cue:
            # Train the relational words too, not just the object name.
            extra = positions(row["text"], mapping, cue["modifier"])
            if p and extra:
                p = sorted(set(p + extra))
            else:
                p = []
        if not p:
            dropped += 1
            continue
        k = cue["step"]
        if not 0 <= k < len(row["route"]):
            raise ValueError("Evidence outside walk")
        if cue["kind"] in {"motion", "place"}:
            if row["route"][k] not in cue["positive"]:
                raise ValueError("Waypoint annotation misses walk")
            matched.add((tuple(cue["span"]), cue["name"]))
        cue["positions"] = p
        cue["tokens"] = [ids[j] for j in p]
        cues.append(cue)
    for plan in label["plans"]:
        validate_decision(plan, row, index)
        if (tuple(plan["span"]), plan["event"]) in matched:
            plans.append(plan)

    # Divide by the number of phrases, not the sum of confidence weights.
    # A single uncertain match should stay weak even if it is the only one.
    for c in cues:
        w = {"order": 0.35, "panorama": 0.6}.get(c["via"], 1.0)
        if c["kind"] in {"room", "object", "structure"} and len(c["positive"]) > 1:
            w *= 0.5
        c["weight"] = w / len(cues)
    row["cues"], row["plans"] = cues, plans
    return dropped


def summarize(cues, plans):
    """Count commands once per metric. A bare room, doorway or route segment
    does not enter the strict object/action/spatial coverage measure.
    """
    kinds = {c["kind"] for c in cues}
    flags = {"total"} | kinds
    if cues:
        flags.add("any")
    if any("bearing" in c for c in cues):
        flags.add("bearing")
    if any(c.get("opposite") for c in cues):
        flags.add("same_class_opposite")
    if any(c["kind"] == "object" and len(c["positive"]) == 1 for c in cues):
        flags.add("one_instance")
    if any(c["via"] != "order" for c in cues):
        flags.add("anchored")
    if any(c["kind"] == "place" and c["name"] != "milestone" for c in cues):
        flags.add("relation")
    if any(c["kind"] == "motion" and c["name"] in ("left", "right") for c in cues):
        flags.add("turn")
    if plans:
        flags.add("plan")
        flags.update(p["kind"] for p in plans)
    if "bearing" in flags or "place" in flags:
        flags.add("space")
    if kinds & {"object", "motion", "place"} or "bearing" in flags:
        flags.add("requested")
    if {"object", "motion", "space"} <= flags:
        flags.add("all_three")
    if len(cues) >= 3:
        flags.add("at_least_three")
    core = [
        c
        for c in cues
        if c["kind"] in {"object", "motion"}
        or "bearing" in c
        or (c["kind"] == "place" and c["name"] != "milestone")
    ]
    if core:
        flags.add("grounded")
    if len(core) >= 3:
        flags.add("grounded_three_or_more")
    if any(c["via"] != "order" for c in core):
        flags.add("grounded_without_order")
    if {"bearing", "relation"} & flags:
        flags.add("spatial_relation")
        if {"object", "motion"} <= flags:
            flags.add("object_motion_relation")
    if any(p["via"] != "order" for p in plans):
        flags.add("plan_without_order")
    return flags


def attach_evidence(maps, samples, folder, human, tokenizer):
    def read(path):
        return json.loads(path.read_bytes())

    ref = read(human / "coverage.json")
    inventory = read(folder / "coverage.json")
    groups = defaultdict(dict)
    for eid, (scene, row) in samples.items():
        groups[scene][eid] = row
    if (
        maps.keys() != groups.keys()
        or inventory["files"].keys() != maps.keys()
        or inventory["graphs"] != ref["graphs"]
        or inventory["labels"] != ref["labels"]
        or ref["used"] != len(samples)
    ):
        raise ValueError("Wrong training inventory for language evidence")
    counts = defaultdict(Counter)
    for sc, group in groups.items():
        path = folder / f"{sc}.json"
        if fingerprint(path) != inventory["files"][sc]:
            raise ValueError("Stale route evidence")
        labels = read(path)
        if labels.keys() != group.keys():
            raise ValueError("Evidence inventory differs from human training IDs")
        mapper = SiteTargets(maps[sc])
        encoded = tokenizer(
            [r["text"] for r in group.values()],
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
        )
        for (eid, row), ids, offsets in zip(
            group.items(), encoded["input_ids"], encoded["offset_mapping"], strict=True
        ):
            dropped = attach_row(row, labels[eid], ids, offsets, maps[sc].index, len(maps[sc].ids))
            mapper.attach(row)
            cues, plans = row["cues"], row["plans"]
            flags = summarize(cues, plans)
            for key in ("total", row["source"]):
                c = counts[key]
                c.update(flags)
                c["labels"] += len(cues)
                c["decisions"] += len(plans)
                c["token_rejects"] += dropped
    for group in counts.values():
        if 2 * group["grounded"] <= group["total"]:
            raise ValueError("Map evidence must cover a majority in each source")
    return {k: dict(v) for k, v in counts.items()}


def plan_loss(scores, destination, plans):
    """Compare executed alternatives at the corresponding draft slot or final goal.

    The second denoising view has a random prefix. Use only the fully masked
    first view so the answer cannot already be present as an input token.
    """
    batch = len(destination)
    if not plans:
        return destination.new_zeros(())
    groups = Counter(i for i, _ in plans)
    device = scores.device
    owner = torch.tensor([i for i, _ in plans], device=device)
    step = torch.tensor([p["step"] for _, p in plans], device=device)
    goal = torch.tensor([p["kind"] == "goal" for _, p in plans], device=device)
    selected = torch.where(goal[:, None], destination[owner], scores[owner * 2, step])

    def cols(key):
        width = max(len(p[key]) for _, p in plans)
        return torch.tensor([p[key] + [-1] * (width - len(p[key])) for _, p in plans], device=device)

    terms = contrast_loss(selected, cols("positive"), cols("negative"))
    weights = terms.new_tensor([(0.35 if p["via"] == "order" else 1.0) / groups[i] for i, p in plans])
    return (weights * terms).sum() / batch
