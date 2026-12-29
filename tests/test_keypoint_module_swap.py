from types import SimpleNamespace as N

import keypoint_module_swap as swap
import numpy as np
import pytest
import torch
from keypoint_attach_starts import departure
from keypoint_surface_evaluation import index_starts
from keypoint_swap_score import summarize
from torch import nn

from cognitive_vln.map_policy.route_alignment import Aligner, AlignmentError


def test_module_cross_never_mutates_source_or_host():
    a, b = nn.Module(), nn.Module()
    for m in (a, b):
        m.bank = object()
        m.reader = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        m.decode = nn.Linear(2, 2)
        m.token = nn.Parameter(torch.rand(2))
    original = a.reader[0]
    c = swap.swapped(a, b, ("reader.0", "token"))
    assert c.reader[0] is b.reader[0] and c.token is b.token
    assert a.reader[0] is original and c.reader[1].weight is a.reader[1].weight
    assert c.decode.weight is a.decode.weight and c.bank is a.bank
    assert c.reader is not a.reader


def test_all_parameter_families_covered_exactly_once(monkeypatch):
    m = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 4))
    monkeypatch.setattr(swap, "PARTS", {"a": ("0",), "b": ("1",)})
    assert swap.partition(m) == {"a": 9, "b": 16}
    swap.PARTS["b"] = ("1", "0.weight")
    with pytest.raises(ValueError, match="Ambiguous"):
        swap.partition(m)


def test_incomplete_reachable_graph_is_not_a_teleport():
    # The visually closest point is across an impassable gap.
    graph = N(links={0: {}, 1: {}}, xyz=np.array([[0, 0, 0.1], [0, 0, 0.5]]))
    surface = N(distance=lambda p, q: float("inf") if q[-1] < 0.2 else 0.5)
    align = Aligner(graph, surface, {"anchor_attachment_m": 0.85})
    assert departure(align, (0, 0, 0)) == (1, 0.5, False)


def test_off_surface_start_must_pass_original_geodesic_check():
    graph = N(links={0: {}}, xyz=np.array([[0.0, 0.0, 0.2]]))
    pf = N(snap_point=lambda p: np.zeros(3))
    surface = N(pf=pf, distance=lambda p, q: 0.2)
    align = Aligner(graph, surface, {"anchor_attachment_m": 0.85})
    assert departure(align, (0, 1, 0)) == (0, 0.2, True)
    for d in [float("inf"), 0.851]:
        surface.distance = lambda p, q, d=d: d if p[1] else 0.2
        with pytest.raises(ValueError, match="No valid entrance"):
            departure(align, (0, 1, 0))
    pf.snap_point = lambda p: np.full(3, np.nan)
    with pytest.raises(AlignmentError, match="NO_ATTACHMENT"):
        departure(align, (0, 1, 0))


def test_unattached_in_denominator_and_swaps_are_paired_per_host():
    def case(hit):
        return {
            "hit": hit,
            "available": 1,
            "anchor": 0,
            "goal": 1,
            "mass": 1,
            "votes": 2,
            "unique": 5,
            "length": 1,
            "missed": 0,
        }

    labels = {
        "early": case(1),
        "early_text": case(0),
        "late": case(0),
        "late_text": case(1),
    }
    rows = [{"long": True, "labels": labels}]
    counts = summarize(rows, 2)
    assert counts["early_text"]["lost"] == counts["late_text"]["won"] == 1
    assert counts["early_text"]["won"] == counts["late_text"]["lost"] == 0
    assert counts["late_text"]["no_start"] == 1


def test_surface_roster_refuses_missing_duplicate_or_nonphysical_starts():
    graphs = {"b": N(links={0: {}}, ids=["node", "object"])}
    assert index_starts(graphs, [("b", "id", 0)]) == {"id": ("b", "node")}
    for missing in (None, 1):
        with pytest.raises(ValueError, match="departure"):
            index_starts(graphs, [("b", "id", missing)])
    with pytest.raises(ValueError, match="departure"):
        index_starts(graphs, [("b", "id", 0)] * 2)
