import math
from dataclasses import dataclass
from types import SimpleNamespace as N

import keypoint_mesh_check as mesh
import keypoint_scene_audit as audit
import keypoint_scene_probe as probe
import keypoint_scene_score as score
import pytest
import torch
from scipy.spatial import cKDTree


def test_grounded_names_require_whole_words_and_keep_duplicate_instances():
    items = {
        "a": "bed",
        "b": "door",
        "c": "door",
        "d": "doorway",
        "e": "other",
        "f": "dining table",
    }
    objs = {i: {"name": k} for i, k in items.items()}
    assert audit.landmark_hits(
        "Bedroom. Two doors, other DINING tables.", items, objs
    ) == ["b", "c", "f"]


def test_coverage_requires_geodesic_and_checks_endpoint_and_breaks_separately():
    a, b = [0, 0, 0], [0.25, 0, 0]
    surface = N(
        distance=lambda u, v: 0.0 if math.dist(u, v) == 0 else math.inf,
        pf=N(snap_point=lambda p: p, get_island=lambda p: int(p[0] > 0)),
    )
    e = {"start_position": a, "goals": [{"position": b}]}
    gt = {"locations": [a, b], "actions": [1, 0]}
    x = audit.check_route(e, gt, surface, {"v4": (cKDTree([a]), [a])})
    assert (
        x["v4_gaps"] == 1
        and not x["connected"]
        and not x["gt_bad_stop"]
        and x["gt_breaks"] == 1
    )
    result = mesh.breaks(surface, e, gt)
    assert result["breaks"] == [(0, 0.25, 0, 1)] and result["step_distances"] == [None]


def test_more_landmarks_do_not_create_movements_or_modify_existing_descriptions():
    @dataclass
    class Map:
        ids: list
        kind: torch.Tensor
        xyz: torch.Tensor
        valid: torch.Tensor
        descriptions: torch.Tensor
        members: torch.Tensor
        flags: torch.Tensor
        link_counts: torch.Tensor
        approach: torch.Tensor
        rows: torch.Tensor
        index: object

    def make(n):
        x = torch.arange(n)
        return Map(
            list(range(n)),
            torch.full((n,), probe.KINDS.index("object")),
            x[:, None].expand(n, 3),
            x >= 0,
            x[:, None],
            x[:, None],
            x[:, None],
            x,
            x,
            torch.tensor([0]),
            object(),
        )

    old, new = make(2), make(14)
    added = probe.append_context(old, new)
    assert old.ids == [0, 1] and added.ids == new.ids
    assert old.index is added.index and old.rows is added.rows
    assert not added.members[2:].any() and not added.link_counts[2:].any()
    shuffled = probe.shuffled(added, torch.arange(2, 14), 173)
    assert shuffled.xyz is added.xyz
    assert torch.equal(shuffled.descriptions[:2], old.descriptions)
    assert sorted(shuffled.descriptions[2:].flatten().tolist()) == list(range(2, 14))
    assert not torch.equal(added.descriptions, shuffled.descriptions)


def test_valid_region_can_differ_from_closest_point_only_for_reachable_stops():
    g = N(ids=["a", "b", "c", "d", "e", "f"], xyz=[[d] for d in (5, 1, 2, 3, 0.1, 0.2)])
    idx = N(
        rows=range(6),
        column=range(6),
        graph=g,
        tree=lambda u: ([0, 1, 1, 1, math.inf, 1],),
        path=lambda u, v: [1] * (118 if v == 5 else 1),
    )
    rooms = {k: k.upper() for k in g.ids}
    assert score.stop_regions(idx, N(distance=math.dist), 0, [0], rooms, 117) == (
        2,
        ["B", "C"],
        "B",
    )
    r = score.region_trace(rooms, ["B", "C"], "B", ["a", "c"])
    assert not r["same_region"] and r["within_region"]
    r = score.region_trace(rooms, ["B", "C"], "B", ["a", "c", "d"])
    assert r["visited_region"] and not r["within_region"]


def test_room_identity_ignores_height_bands_and_abstains_on_unmarked_rooms():
    rooms = {
        "a": "mp3d_r1_f2",
        "b": "mp3d_r1_f3",
        "c": "mp3d_r2_f2",
        "d": "unlabelled_f4",
    }
    x = score.wrong_rooms(rooms, [rooms["a"]], ["b"] * 8)
    assert not x["all_out"] and x["unique_rooms"] == 1
    assert score.wrong_rooms(rooms, [rooms["a"]], ["c"] * 8)["all_out"]
    assert score.wrong_rooms(rooms, [rooms["a"]], ["d"] * 8) is None
    assert score.wrong_rooms(rooms, [rooms["d"]], ["c"] * 8) is None


def test_paired_counts_do_not_drop_no_start_or_treat_missing_variant_as_loss():
    def pair(a, b):
        return {
            "attached": 1,
            "variants": {
                "original": {"hit": a},
                "test": {"hit": b, "available": 1, "goal": 1},
            },
        }

    stats = score.change(
        [pair(1, 0), pair(0, 1), {"attached": 0, "variants": {}}], "test"
    )
    assert stats == {"n": 3, "hit": 1, "won": 1, "lost": 1, "goal": 2, "available": 2}
    with pytest.raises(ValueError, match="Missing trial"):
        score.change([pair(1, 1)], "oops")
