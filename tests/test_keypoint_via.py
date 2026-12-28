"""Expansion routes must change the task while preserving the original batch budget."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest


def route_fixture():
    from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph
    from keypoint_paths import PointIndex
    from keypoint_via_routes import landmark_text

    xyz = np.array([[0., 0., 0.], [0., 0., -10.], [10., 0., -10.]])
    graph = GeometryGraph(xyz, ["a", "b", "c"], range(3), dict(radius_m=15., min_move_m=.3))
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        graph.add(a, b, Edge(xyz[[a, b]].tolist(), float(np.linalg.norm(xyz[a]-xyz[b]))))
    old = dict(source="landmarks", nodes=[0, 2], id="landmarks/s/1", stops=[2])
    row = dict(old, nodes=[0, 1, 2], replaces=old["id"], id=old["id"] + "/via",
               visits=[[1, "desk"], [2, "lamp"]], heading=0., variant=0,
               text=landmark_text(["desk", "lamp"], 0), geodesic=200**.5)
    names = {1: [("desk", [xyz[1]])], 2: [("lamp", [xyz[2]])]}
    return row, old, graph, PointIndex(graph), names


def test_direct_path_must_miss_the_required_object_and_preserve_the_original_goal():
    from keypoint_via_routes import certify, clears

    row, old, g, ix, labels = route_fixture()
    assert certify(row, old, g, ix, labels) == 2
    assert not clears(g, [0, 2], [5., 0., -5.])
    for broken in (dict(row, text=row["text"].replace("desk", "sofa")),
                   dict(row, source="scale"), dict(row, nodes=[0, 2]),
                   dict(row, stops=[1, 2]), dict(row, visits=row["visits"][::-1])):
        with pytest.raises(ValueError):
            certify(broken, old, g, ix, labels)
    labels[1] = [("desk", [[5., 0., -5.]])]
    with pytest.raises(ValueError):
        certify(row, old, g, ix, labels)


def test_unlabelled_map_cannot_give_a_semantic_route():
    from keypoint_via_routes import certify

    row, old, g, ix, _ = route_fixture()
    with pytest.raises(ValueError, match="marker"):
        certify(row, old, g, ix, {})


def test_same_name_far_apart_is_not_a_unique_instruction():
    from keypoint_via_routes import marker_names

    g = SimpleNamespace(xyz=np.array([[0., 0., 0.], [9., 0., 0.]]), links={0: {}, 1: {}})
    layout = dict(anchors={"0": 0, "1": 1}, owners=[1, 2], votes={},
                  objects=[["a", "lamp", 1, [0., 0., 0.]], ["b", "lamp", 2, [9., 0., 0.]]])
    assert not marker_names(g, layout)
    layout["votes"] = {"1": "office", "2": "bedroom"}
    names = marker_names(g, layout)
    assert names[0][0][0] == "lamp in the office" and names[1][0][0] == "lamp in the bedroom"


def test_overlay_keeps_batch_schedule_and_old_pool_across_eight_epochs():
    from keypoint_mixed_data import epoch_pools, apply_via_routes, make_plan

    def demo(name, count):
        return SimpleNamespace(scene="s", eid=name, words=name, cost=[count], route=(1, 2),
                               samples=[dict(initial_rotation=[0., 0., 0., 1.])])
    original = {f"{s}/s/{j}": demo(f"{s}/s/{j}", 1)
                for s in ("scale", "landmarks") for j in range(32)}
    replacements = {i: demo(i + "/via", 2) for i in original if i.startswith("landmarks/")}
    seen = Counter()
    for ep in range(1, 9):
        pools = epoch_pools({}, {}, original, ep)
        plan = make_plan(pools, f"seed/{ep}")
        before = [(s, list(ids)) for s, (ids, _) in plan]
        info = apply_via_routes(pools, plan, replacements)
        for (s, old), (src, (ids, _)) in zip(before, plan, strict=True):
            assert s == src
            assert ids == [i + "/via" if i in replacements else i for i in old]
            seen.update(ids)
            for i in ids:
                assert pools[s].texts[i] == i == pools[s].demos[i].eid
        assert sum(info["counts"].values()) == sum(i in replacements for _, group in before for i in group)
    assert seen == Counter({d.eid: 1 for d in replacements.values()} |
                           {i: 2 for i in original if i.startswith("scale/")})
    assert not any(i.endswith("/via") for i in original)
