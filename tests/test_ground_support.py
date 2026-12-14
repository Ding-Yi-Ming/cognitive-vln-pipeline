"""Sensor-only landing calibration and local compact heightfield checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from cognitive_vln.io import read_json
from cognitive_vln.mapping.coverage import assess
from cognitive_vln.mapping.elevation import ElevationEvidence
from cognitive_vln.mapping.geometry import Fusion
from cognitive_vln.mapping.ground_support import step_filter
from cognitive_vln.mapping.manual import Recorder
from cognitive_vln.mapping.multilevel import elevation_passages
from cognitive_vln.mapping.tread_spans import span_connections, tread_step


def test_two_pass_step_filter_counts_only_supported_cells():
    # With a one-cell disk the step occurs at the two middle cells.
    # The second pass counts one or two critical cells out of four.
    h = np.array([[0., 0., .2, .2, np.nan, np.nan]])
    result = step_filter(h, .1, critical=.1, first_radius=.1, second_radius=.1)
    np.testing.assert_allclose(result, [[.5, 0., 0., .5, 1., np.nan]], atol=1e-8)
    with pytest.raises(ValueError):
        step_filter(h, .1, critical_cells=0)


def test_compact_spans_require_shared_headroom_and_climb():
    cols = {(0, 0): [(0, 65)], (1, 0): [(8, 120)], (0, 1): [(9, 120)],
            (-1, 0): [(-4, 63), (75, 180)], (1, 1): [(0, 120)]}
    assert span_connections(cols, 60, 8)[((0, 0), 0)] == [((-1, 0), -4)]


def cloud(height):
    return np.array([[x*.1+.05, height(x,z), z*.1+.05]
                     for x in range(-8,9) for z in range(-9,10)])


START = [.05, .54, .05]
END = [.05, .54, -.20]


def landing(tmp_path, linked=True):
    cfg = read_json("configs/main.json")
    cfg["mapping"]["safety_margin_m"] = 0.
    rec = Recorder(tmp_path, None, cfg)
    f = rec.fusion = Fusion(.1, .1, 0.)
    f.observe_points(cloud(lambda x,z: .30), [0,1.6,0], START, raycast=False)
    before = [.05, .54, .35]
    if linked:
        f.motion([{"position":before}, {"action":"move_forward", "position":START}])
    else:
        for p in np.linspace(before, START, 7):
            f.visit(p)
    rec.sync_grid()
    return rec


def test_walked_landing_recovered_without_mutating_depth_or_creating_a_storey(tmp_path):
    rec = landing(tmp_path)
    f = rec.fusion
    row = f.floor(START[1])
    raw = row["drop"].copy()
    layer = rec.fused_layers[0]
    cell = layer.index(END)
    assert (0, -2) in raw and not row["floor"]
    assert layer.contains(cell)
    assert layer.xyz(cell)[1] == pytest.approx(.54)
    assert layer.support_xyz(cell)[1] == pytest.approx(.30)
    assert rec.forward_guard(START, END) is None
    assert f.finalize()[0].support_heights == layer.support_heights
    assert raw == row["drop"]
    old = {"floor_id":layer.id, "elevation_path":[START, [.05,.30,-.20]],
           "classification":"elevation_passage", "elevation_direction":"down", "approach_position":START}
    active,audit,_ = assess([layer], START, {"robot_clearance_m":.1}, fusion=f)
    assert audit["verified_cross_layer_links"] == 0
    assert not elevation_passages(f, active, [old])
    assert not elevation_passages(f, active, incremental=False)


def test_independent_visits_cannot_anchor_a_landing(tmp_path):
    rec = landing(tmp_path, linked=False)
    assert not rec.fused_layers[0].support_heights
    assert rec.forward_guard(START, END) is not None


@pytest.mark.parametrize("veto", ["gap", "drop", "body", "collision", "lidar_hit", "water"])
def test_new_evidence_invalidates_calibration_and_blocks_step(tmp_path, veto):
    rec = landing(tmp_path)
    f = rec.fusion
    key = (0,-2)
    row = f.floor(START[1])
    if veto == "collision":
        row["collision"].add(key)
    elif veto == "water":
        f.hazards.votes[row["id"]]["water"][key]["sample"] = (0, 1, 0)
    elif veto == "lidar_hit":
        row["lidar_hit"][key] += 1
    else:
        col = f.elevation.columns[key]
        if veto != "body":
            col.clear()
        if veto == "drop":
            col.add(-3)
        if veto == "body":
            col.add(47)
    f.invalidate(row["id"])
    rec.sync_grid()
    layer = rec.fused_layers[0]
    assert key not in layer.support_heights
    assert not layer.contains(layer.index(END),layer.free)
    assert rec.forward_guard(START, END) is not None


@pytest.mark.parametrize("rise", [.175, -.175, .20])
def test_oblique_tread_is_walkable_only_with_complete_swept_support(rise):
    e = ElevationEvidence(.1, .10, 1.5)
    e.observe(cloud(lambda x,z: 0. if z >= 0 else rise))
    a, b = [.05,0.,.06], [.20,0.,-.14]
    clear = lambda p: False
    assert e.step(a, b, clear) is None
    path = tread_step(e, a, b, clear)
    assert path is not None and path[-1][1] == pytest.approx(rise)
    assert tread_step(e, a, b, lambda p: e.key(p) == (1,-1)) is None
    e.columns[(1,-1)].clear()
    assert tread_step(e, a, b, clear) is None


def test_no_cliff_can_be_used_as_a_step():
    for rise in (-.225,.225):
        e = ElevationEvidence(.1,.1,1.5)
        e.observe(cloud(lambda x,z: 0. if z >= 0 else rise))
        assert tread_step(e, [.05,0.,.06], [.20,0.,-.14], lambda p: False) is None


def test_observing_same_landing_from_next_tread_does_not_break_links(tmp_path):
    rec = landing(tmp_path)
    f = rec.fusion
    before = rec.fused_layers[0]
    # The new foot pose is low enough to yield ordinary floor votes.
    pts = cloud(lambda x,z: .30)
    f.observe_points(pts[pts[:,2] < 0], [0,1.3,0], [.05,.34,-.20], raycast=False)
    rec.sync_grid()
    after = rec.fused_layers[0]
    assert f.floor(.54)["floor"][(0,-2)]
    assert after.xyz(after.index(END)) == pytest.approx(before.xyz(before.index(END)))
    for layer in [after,f.finalize()[0]]:
        active,_,_ = assess([layer], START, {"robot_clearance_m":.1})
        assert active[0].contains(active[0].index(END))
        assert not elevation_passages(f,active)
        assert not elevation_passages(f,active,incremental=False)


def test_report_rise_from_observed_origin_not_biased_pose(tmp_path):
    rec = landing(tmp_path)
    f = rec.fusion
    # 12.5 cm up from the physical surface, below the navigation pose.
    f.observe_points(cloud(lambda x,z: .425 if z < 0 else .30),
                     [0,1.6,0], START, raycast=False)
    rec.sync_grid()
    rec.sim = SimpleNamespace(pose=lambda: {"position":START},
                              forward=lambda: np.array([0.,0.,-1.]))
    assert rec.options()["+0"] == 1
    assert rec.elevation_options["+0"]["rise_m"] == pytest.approx(.125)


def test_flat_sweep_needs_a_calibrated_origin_and_unobstructed_width():
    e = ElevationEvidence(.1, .1, 1.5)
    e.observe(cloud(lambda x,z: .30))
    def clear(p):
        return False
    assert tread_step(e, START, END, clear) is None
    assert tread_step(e, START, END, clear, landing_y=.3) is not None
    e.observe([[.15, 1.25, -.05]])
    assert tread_step(e, START, END, clear, landing_y=.3) is None
