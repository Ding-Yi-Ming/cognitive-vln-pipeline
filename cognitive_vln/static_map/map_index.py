"""Canonical CPU structure. Directory IDs and original node rows are distinct spaces."""

from collections import defaultdict
import torch
from .data import KINDS, RELATIONS

DIRECT, ANCHOR, DERIVED, BOUNDARY = 1, 2, 4, 8


def longs(v):
    return torch.tensor(list(v), dtype=torch.long)


def table(rows, width):
    return longs(sorted(rows)).reshape(-1, width).T.contiguous()


def segments(sets):
    ptr, rows = [0], []
    for s in sets:
        rows.extend(sorted(s))
        ptr.append(len(rows))
    return longs(ptr), longs(rows)


def build_index(g):
    kinds = g["kind"].tolist()
    n = len(kinds)
    if not n or min(kinds) < 0 or max(kinds) >= len(KINDS):
        raise ValueError("Invalid node table")
    rooms = [i for i, k in enumerate(kinds) if KINDS[k] == "region"]
    rid = {a: i for i, a in enumerate(rooms)}
    base = g["base_region"]
    if (
        base.shape != (n,)
        or base.dtype != torch.bool
        or any(i not in rid for i in base.nonzero().flatten().tolist())
    ):
        raise ValueError("invalid base region")
    members = [defaultdict(int) for _ in rooms]
    parents, passages, approaches = set(), set(), set()
    direct = defaultdict(set)
    derivations = set()
    if g["edge"].shape != (2, len(g["rel"])):
        raise ValueError("bad edges")
    for e, ((a, b), rel) in enumerate(zip(g["edge"].T.tolist(), g["rel"].tolist())):
        if not (0 <= a < n and 0 <= b < n and 0 <= rel < len(RELATIONS)):
            raise ValueError("edge range")
        k = RELATIONS[rel]
        if k == "membership":
            if a in rid or b not in rid:
                raise ValueError(k)
            direct[a].add(rid[b])
            members[rid[b]][a] |= DIRECT
        elif k == "region_anchor":
            if b in rid:
                raise ValueError(k)
            members[rid[a]][b] |= ANCHOR
        elif k == "object_approach":
            if (KINDS[kinds[a]], KINDS[kinds[b]]) != ("object", "approach"):
                raise ValueError(k)
            approaches.add((a, b))
        elif k == "region_parent":
            parents.add((rid[a], rid[b]))
        elif k == "connected_passage":
            passages.update([(rid[a], b, e), (rid[b], a, e)])
        elif k == "portal_region":
            if KINDS[kinds[a]] != "portal":
                raise ValueError(k)
            members[rid[b]][a] |= BOUNDARY
            passages.add((rid[b], a, e))
    for obj, p in approaches:
        for r in direct[obj]:
            members[r][p] |= DERIVED
            derivations.add((r, obj, p))
    reverse = [set() for _ in kinds]
    src = []
    for r, rows in enumerate(members):
        for i, source in sorted(rows.items()):
            src.append(source)
            reverse[i].add(r)
    ptr, rows = segments(members)
    nptr, nrows = segments(reverse)
    local = [a for a in range(n) if a not in rid]
    return dict(
        region_rows=longs(rooms),
        base_region_mask=base[rooms],
        local_node_index=longs(local),
        region_member_ptr=ptr,
        region_member_rows=rows,
        region_member_source=longs(src),
        node_region_ptr=nptr,
        node_region_rows=nrows,
        region_passage_index=table(passages, 3),
        region_parent_index=table(parents, 2),
        object_approach_index=table(approaches, 2),
        derived_membership_index=table(derivations, 3),
        unassigned_node_rows=longs(i for i in local if not reverse[i]),
    )


def validate_index(g, idx):
    ref = build_index(g)
    if ref.keys() != idx.keys():
        raise ValueError("index fields")
    for key, v in ref.items():
        if idx[key].dtype != v.dtype or not torch.equal(idx[key].cpu(), v):
            raise ValueError(key)
