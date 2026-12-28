"""Matched short and long commands share a pose but must disagree on where to stop."""
from types import SimpleNamespace
from collections import Counter

import numpy as np
import pytest

from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
from keypoint_mixed_data import include_prefixes
from keypoint_motion import geometry, instruction
from keypoint_paths import PointIndex
from keypoint_prefix import candidates, terminals


def motion_pair(ambiguous=False):
    xyz = np.array([[0., 0., 0.], [0., 0., -6.], [7., 0., -6.], [7., 0., -12.],
                    [7.2 if ambiguous else 20., 0., -6.]])
    g = GeometryGraph(xyz, list("abcde"), range(5), dict(radius_m=15., min_move_m=.1))
    for a, b in ((0, 1), (1, 2), (2, 3), (0, 3)):
        g.add(a, b, Edge(xyz[[a, b]].tolist(), float(np.linalg.norm(xyz[b]-xyz[a]))))
    legs = geometry(g, [0, 1, 2, 3], 0.)
    row = dict(id="geometry/s/a/via", source="geometry", heading=0.,
               nodes=[0, 1, 2, 3], text=instruction(legs, True), legs=legs,
               cost=2, entry_cost=2, stops=[3])
    return g, PointIndex(g), row


def test_prefix_preserves_spoken_turns_and_verified_stop_set():
    g, ix, long = motion_pair()
    short, = candidates(long, g, ix, {}, {2: {1, 2}})
    assert short["nodes"] == [0, 1, 2] and short["stops"] == [1, 2]
    assert short["text"] == instruction(long["legs"][:2], True)
    assert short["entry_cost"] == short["cost"] == 1
    for invalid in ({}, {2: {0, 2}}, {2: {2, 3}}, {2: {1}}):
        assert not list(candidates(long, g, ix, {}, invalid))
    assert not list(candidates(dict(long, entry_cost=1), g, ix, {}, {2: {2}}))
    g, ix, long = motion_pair(ambiguous=True)
    assert not list(candidates(long, g, ix, {}, {2: {2}}))


def test_reject_conflicting_goal_sets_and_missing_landmark_evidence():
    assert terminals([dict(nodes=[0, 2], stops=[2]), dict(nodes=[1, 2], stops=[2, 3])]) == {}
    g, ix, row = motion_pair()
    row.update(source="landmarks", visits=[[2, "desk"], [3, "lamp"]], variant=0)
    names = {2: [("desk", [g.xyz[2]])]}
    short, = candidates(row, g, ix, names, {2: {2}})
    assert short["text"] == "Walk to the desk and stop nearby."
    assert not list(candidates(row, g, ix, {}, {2: {2}}))


@pytest.mark.parametrize("existing", [0, 3, 15])
def test_pair_schedule_keeps_all_originals_and_never_splits_or_repeats(existing):
    def demo(eid):
        return SimpleNamespace(scene="s", eid=eid, words=eid)

    pairs = {f"g{i}": (demo(f"g{i}"), demo(f"p{i}")) for i in range(21)}
    initial = {name: parent for name, (parent, _) in list(pairs.items())[:existing]}
    initial["single"] = demo("single")
    pool = SimpleNamespace(demos=initial.copy(), texts={k: k for k in initial})
    plan = [("geometry", (list(initial), [])), ("r2r", (["human"], [["human", "rewrite"]]))]
    stats = include_prefixes({"geometry": pool}, plan, pairs, "test")
    assert stats["already_scheduled"] == existing
    assert stats["additional_parents"] == len(pairs)-existing
    assert stats["new_prefixes"] == len(pairs)
    assert ("r2r", (["human"], [["human", "rewrite"]])) in plan
    batches = [ids for s, (ids, _) in plan if s == "geometry"]
    assert max(map(len, batches)) <= 16
    assert Counter(i for ids in batches for i in ids) == Counter(pool.demos.keys())
    assert set(initial) <= pool.demos.keys() == pool.texts.keys()
    assert all(any(i in ids and prefix.eid in ids for ids in batches)
               for i, (_, prefix) in pairs.items())
