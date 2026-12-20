from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cognitive_vln.pipeline.point_landmarks import POINT_MODE
from cognitive_vln.semantic.directional_bindings import (
    _alternatives, _eligible, _measurements, inherited_views, side,
)


def test_map_axes_and_ambiguous_center():
    center = [10, .8, 20]
    assert side([10, 0, 19], center) == "N"
    assert side([11, 1, 20], center) == "E"
    assert side([9, 0, 21], center) == "SW"
    assert side([10, 0, 20.05], center) is None


def test_only_supported_same_source_evidence_survives():
    def observed(frame):
        return {"frame": frame, "values": {"center_xyz": [0., .6, .1]}}

    obj = {"category": "chair", "gpt_object_review": "confirmed",
           "attributes": [observed("a:f"), observed("b:f")]}
    rows = {"keep": obj, "donor": obj, "position": obj, "other": dict(obj, category="bench"),
            "uncertain": dict(obj, gpt_object_review="uncertain"),
            "point": dict(obj, localization_mode=POINT_MODE)}
    within = {"filtered": {k: {"reference": "keep", "reason": "same_source_surface_coverage"}
                           for k in rows if k != "keep"}}
    within["filtered"]["position"]["reason"] = "position"
    hints = inherited_views(rows, within)
    assert [m["donor"] for m in hints["keep"]] == ["donor", "donor"]
    hints["keep"].append({"point": [.18, .6, .1], "frame": "c:f", "donor": "donor"})
    reflection = observed("d:f")
    reflection["values"]["possible_reflection"] = True
    measurements = _measurements({"detections": [observed("a:f"), reflection]}, hints["keep"],
                                 np.array([[-.2, -.2], [.2, .2]]))
    assert [m["frame"] for m in measurements] == ["a:f", "b:f"]
    assert _measurements({"detections": []}, hints["keep"], np.array([[-.2, -.2], [.2, .2]])) == []


def station(x, z, **kwargs):
    return dict(position=[x, 0., z], regions=["room"], floor=1, adjacent=["edge"], **kwargs)


def grid():
    return SimpleNamespace(id=1, cell=.1, free=np.ones((1, 1), bool), contains=lambda c: True, index=lambda p: (0, 0))


@pytest.mark.parametrize("changes", [
    {"regions": ["other"]}, {"floor": 2}, {"adjacent": []}, {"generated_for_approach": True},
    {"navigation_attributes": {"can_stop": False}}, {"navigation_attributes": {"can_traverse": False}},
])
def test_ineligible_landing(changes):
    node = station(.5, .5)
    assert _eligible(node, "room", grid(), np.array([[False]]))
    assert not _eligible(node, "room", grid(), np.array([[True]]))
    assert not _eligible({**node, **changes}, "room", grid(), np.array([[False]]))


def test_require_depth_but_leave_direction_selection_to_export():
    nodes = {"main": station(0, -.8), "same": station(0, -.7), "opposite": station(0, .9),
             "closer": station(0, .65), "far": station(2, 0)}
    primary = {"node": "main", "kind": "near_landmark", "approach_quality": "near",
               "approach_range_m": .6, "status": "observation_supported_landing",
               "evidence_ref": "a:f", "visibility_method": "registered_observation"}
    obj = {"position": [0, .6, 0], "targets": [primary], "region": "room"}
    observer = Mock(frames={"a": {"views": {"f": {}}}})
    observer.pose.return_value = [0, 0, 1]
    args = (obj, nodes, grid(), np.array([[False]]), observer,
            [{"frame": "a:f", "point": [0, .6, 0]}], np.array([[-.2, -.2], [.2, .2]]), {"opposite"})
    observer.multi_view_sightline.return_value = None
    assert not list(_alternatives(*args))
    observer.multi_view_sightline.return_value = ["a:f", "b:f"]
    alternatives = list(_alternatives(*args))
    assert {t["node"] for t in alternatives} == {"opposite", "same", "closer"}
    alt = alternatives[0]
    assert alt["node"] == "opposite" and alt["approach_range_m"] == .7
    assert alt["visibility_evidence_refs"] == ["a:f", "b:f"]
    assert obj["targets"] == [primary]
