"""Bounded visual identity groups built from candidate edges, not geometric unions."""
from collections import defaultdict
from itertools import combinations

PROTOCOL = "packed_visual_identity_partition_v3_open_gpt_names"
MAX_MEMBERS = 8
PROMPT = """Inspect the marked masks of ALL candidates in this small spatial group.
Partition them into physical objects. Each candidate ID must appear exactly once:
in a group of the same physical object (including a singleton), or in uncertain.
Do not count each view or each isolated part of a carrier as a new object.
Adjacent chairs, separate lamps, separate curtain panels and other independent
objects must remain separate even if their masks or positions overlap.
Same scene, similar color, nearby coordinates and proposed category are NOT
identity evidence. Compare distinctive structure, installation and surroundings.
Rendered and native RGB-D can differ in appearance and measured coordinates.
Inspect all provided survey outlines; use uncertain for any unresolved identity
or mixed candidate. Name the physical carrier with the most accurate short
ordinary English noun phrase, even if outside the detector vocabulary.
Use the SAME category for every member of one physical identity group.
A partial view of an identifiable carrier can have the carrier category.
Do not change positions, invent geometry or infer identity through a chain.
Return exactly {"objects":[{"members":["actual_id", "actual_id"],
"evidence":"one short distinctive visual reason"}],
"categories":{"actual_id":"chair"},"uncertain":["actual_id"]}.
Use actual input IDs. categories must cover exactly the certain IDs.
Each objects entry is one independently verified physical identity, not a
semantic family. Use singleton entries for clearly separate objects.
For packed requests, return a JSON object keyed by the supplied group IDs; each value has exactly the above structure. Partition each group independently; never mix IDs from different groups.
No markdown or extra fields.
"""

def plan_groups(pairs, max_members=MAX_MEMBERS):
    """Cover every candidate edge in a bounded star, including dense clusters.

    Overlapping groups are allowed; an edge is reviewed exactly once.
    Nothing in this scheduling step is an identity decision.
    """
    if max_members < 2:
        raise ValueError("identity groups need at least two members")
    remaining = set(pairs)
    incident = defaultdict(set)
    for pid, p in pairs.items():
        incident[p["target"]].add(pid)
        incident[p["reference"]].add(pid)
    groups = []
    while remaining:
        # Prefer a rendered reference with many direct candidates.
        def priority(eid):
            active = incident[eid] & remaining
            cross = sum(pairs[k].get("cross_source", False)
                        and pairs[k]["reference"] == eid for k in active)
            return (-cross, -len(active), eid)
        anchor = min((eid for eid in incident if incident[eid] & remaining), key=priority)
        ordered = sorted(incident[anchor] & remaining,
                         key=lambda k: (not pairs[k].get("cross_source", False),
                                        pairs[k].get("distance_m", 0), k))
        ids = {anchor}
        for pid in ordered:
            p = pairs[pid]
            ids.update((p["target"], p["reference"]))
            if len(ids) >= max_members:
                break
        covered = sorted(pid for pid in remaining
                         if {pairs[pid]["target"], pairs[pid]["reference"]} <= ids)
        if not covered:
            raise RuntimeError("identity group failed to cover a candidate edge")
        groups.append({"anchor": anchor, "members": sorted(ids), "pairs": covered})
        remaining.difference_update(covered)
    return groups

def partition_verdicts(value, members, pairs):
    """Convert a complete explicit partition into direct pair verdicts.

    Invalid or incomplete partitions cannot suppress any object. The returned
    distinct veto includes non-edge members, to prevent contradictory merges.
    """
    if not isinstance(value, dict) or set(value) != {"objects", "categories", "uncertain"}:
        raise ValueError("invalid identity partition fields")
    if not isinstance(value["objects"], list) or not isinstance(value["categories"], dict) or not isinstance(value["uncertain"], list):
        raise ValueError("invalid identity partition types")
    expected = set(members)
    uncertain = value["uncertain"]
    if any(not isinstance(eid, str) for eid in uncertain) or len(set(uncertain)) != len(uncertain):
        raise ValueError("invalid uncertain IDs")
    seen = set(uncertain)
    assignments, reasons = {}, {}
    for i, group in enumerate(value["objects"]):
        if not isinstance(group, dict) or set(group) != {"members", "evidence"}:
            raise ValueError("invalid physical object group")
        ids, reason = group["members"], group["evidence"]
        if (not isinstance(ids, list) or not ids or any(not isinstance(e, str) for e in ids)
                or len(set(ids)) != len(ids) or seen.intersection(ids)
                or not isinstance(reason, str) or not reason.strip() or len(reason) > 240):
            raise ValueError("overlapping or invalid physical identity group")
        seen.update(ids)
        for eid in ids:
            assignments[eid] = i
            reasons[eid] = reason
    categories = value["categories"]
    if seen != expected or set(categories) != set(assignments) or any(
            not isinstance(c, str) or not c.strip() for c in categories.values()):
        raise ValueError("partition must cover exactly the supplied IDs")
    distinct = {frozenset((a,b)) for a,b in combinations(sorted(assignments),2)
                if assignments[a] != assignments[b]}
    raw = {}
    for pid, p in pairs.items():
        a,b = p["target"],p["reference"]
        relation = ("uncertain" if a not in assignments or b not in assignments else
                    "same_object" if assignments[a] == assignments[b] else "distinct")
        raw[pid] = {"relation": relation, "target_category": categories.get(a),
                    "reference_category": categories.get(b),
                    "evidence": reasons[a] if relation == "same_object" else
                    "separate physical groups" if relation == "distinct" else "unresolved visual identity"}
    return raw, distinct

def spatial_batches(queue, pairs, size):
    """Keep conflict neighbors together without increasing batch count."""
    pending = list(queue)
    neighbors = defaultdict(set)
    for p in pairs.values():
        a,b = p["target"],p["reference"]
        neighbors[a].add(b)
        neighbors[b].add(a)
    batches = []
    while pending:
        batch = [pending.pop(0)]
        while pending and len(batch) < size:
            adjacent = set().union(*(neighbors[eid] for eid in batch))
            index = next((i for i,eid in enumerate(pending) if eid in adjacent),0)
            batch.append(pending.pop(index))
        batches.append(batch)
    return batches

def deduplicate_images(images, context):
    """Reuse identical evidence paths; never merge distinct mask outlines."""
    index, remap, unique = {}, {}, []
    for i, path in enumerate(images,1):
        if path not in index:
            unique.append(path)
            index[path] = len(unique)
        remap[i] = index[path]
    for info in context.values():
        for entry in info["image_layout"]:
            entry["image"] = remap[entry["image"]]
        for conflict in info.get("identity_conflicts",[]):
            for entry in conflict["reference_image_layout"]:
                entry["image"] = remap[entry["image"]]
    return unique


def pack_groups(groups, max_members=MAX_MEMBERS):
    """Pack disjoint groups into bounded requests without extra evidence.

    Group identities remain independent even when several are sent together.
    First-fit decreasing reduces calls for the many two-member groups.
    """
    indexed = [(f"g{i:05d}", group) for i,group in enumerate(groups,1)]
    packs, used = [], []
    for gid,group in sorted(indexed,key=lambda item:(-len(item[1]["members"]),item[0])):
        members=set(group["members"])
        if len(members)>max_members:
            raise ValueError("identity group exceeds request member budget")
        for i,ids in enumerate(used):
            if not members.intersection(ids) and len(members)+len(ids)<=max_members:
                packs[i].append((gid,group))
                ids.update(members)
                break
        else:
            packs.append([(gid,group)])
            used.append(set(members))
    return packs
