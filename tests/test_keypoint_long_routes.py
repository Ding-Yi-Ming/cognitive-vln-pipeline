"""Guard the added sources, long-route sampling, and causal first-move replay."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest


def test_a_turn_after_arrival_does_not_make_entry_multi_step():
    from keypoint_long_routes import first_entry_cost

    route = (13, 20, 4, 33, 20, 18)
    end = [2, 3, 4, 5, 5]
    assert first_entry_cost(route, end, {18}) == 3
    assert first_entry_cost(route, end, {33, 18}) == 2
    assert first_entry_cost(route, end, {20, 18}) == 1
    with pytest.raises(ValueError):
        first_entry_cost(route, end, {4})


def test_distance_uses_nearest_legal_stop_even_off_the_demonstration():
    from keypoint_long_routes import distant_variants

    index = SimpleNamespace(column={2: 0, 31: 1, 8: 2}, tree=lambda u: (np.array([9., 2., 13.]),))
    maps = SimpleNamespace(memories={"a": SimpleNamespace(index=index)})
    demo = SimpleNamespace(scene="a", route=(7, 2, 8), end=[1, 2])
    core = {"r2r": SimpleNamespace(demos=dict(a=demo, b=demo, c=demo, d=demo))}
    valid = dict(a={8}, b={8, 31}, c={2, 8}, d={8})
    assert distant_variants(core, {"a", "b", "c"}, maps, valid) == {"a"}


def test_numeric_route_requires_a_real_detour_and_unambiguous_endpoint():
    from keypoint_long_routes import motion_filter
    from keypoint_motion import instruction

    xyz = np.array([[0., 0., 0.], [0., 0., -10.], [10., 0., -10.], [10.1, 0., -10.]])
    graph = SimpleNamespace(xyz=xyz, edge=lambda u, v: SimpleNamespace(path=xyz[[u,v]]))
    index = SimpleNamespace(rows=np.array([0,1,2]), path=lambda u,v: [2])
    legs = [[0, 10.], [90, 10.]]
    row = dict(node=0, nodes=[0,1,2], geodesic=14., heading=0., legs=legs,
               minimum_to_entry=2, text=instruction(legs, True))
    assert motion_filter(row, graph, index) is None
    assert motion_filter(dict(row, minimum_to_entry=1), graph, index) == "single"
    assert motion_filter(dict(row, geodesic=11.9), graph, index) == "short"
    index.path = lambda u, v: [1, 2]
    assert motion_filter(row, graph, index) == "direct_within_tolerance"
    index.rows = np.arange(4)
    assert motion_filter(row, graph, index) == "ambiguous_endpoint"
    with pytest.raises(ValueError, match="command"):
        motion_filter(dict(row, text=row["text"].replace("right", "left")), graph, index)


def test_never_turn_an_intermediate_stop_condition_into_a_move():
    from keypoint_long_routes import compose_text

    assert compose_text("Go to the door and stop.", "Turn right.") == (
        "go to the door. From there, turn right.")
    assert compose_text("Stop before the first door.", "Walk outside.") is None
    assert compose_text("Do not wait.", "Turn left.") is None


def test_new_exposures_are_additive_and_do_not_move_the_scale_shards():
    from keypoint_mixed_data import epoch_pools
    from rxr_scratch_batches import Pool

    def make(i):
        return SimpleNamespace(eid=i, words=i, scene="a")

    demos = {str(i):make(str(i)) for i in range(32)}
    base = {"r2r": Pool(demos, dict.fromkeys(demos), {0: list(demos)}, {})}
    variants = {i:make("rewrite/" + i) for i in demos}
    tasks = {"geometry/" + i:make("geometry/" + i) for i in demos}
    focus = set(list(demos)[::2])
    supplements = {"composed": {"composed/a/0/1": make("composed/a/0/1")}}
    counts = Counter()
    for epoch in range(1, 9):
        old = epoch_pools(base, variants, tasks, epoch)
        new = epoch_pools(base, variants, tasks, epoch, focus=focus, long_routes=supplements)
        assert old["geometry"].demos == new["geometry"].demos
        assert old["r2r"].demos.keys() <= new["r2r"].demos.keys()
        assert new["composed"].demos == supplements["composed"]
        counts.update(new["r2r"].demos.keys())
    assert all(counts[i] == 8 for i in demos)
    assert all(counts[d.eid] == (4 if i in focus else 2) for i, d in variants.items())


def test_short_arrival_only_replayed_for_observed_recoverable_failure():
    from keypoint_supervision import training_decisions

    demo = SimpleNamespace(eid="u", scene="s", words=None, events=list(range(4)),
                           samples=[dict(t=u) for u in range(4)], route=(0,1,2,3),
                           cost=(1,1,1,0), end=[3,3,3])

    def steps(trial):
        return [x["t"] for x in training_decisions(demo, trial=trial).samples]

    assert steps(None) == [0,3]
    for near in (True, False):
        for far in (True, False):
            result = steps(dict(near=dict(node=1, success=near), far=dict(node=3, success=far)))
            assert result == ([0,1,3] if far and not near else [0,3])
    with pytest.raises(ValueError, match="disagree"):
        steps(dict(near=dict(node=2), far=dict(node=3)))
