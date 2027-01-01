import pytest

from cognitive_vln.semantic.navigation_protocol import OFFICIAL_LANDING_METHOD
from keypoint_complete_inputs import validated_bindings


def test_alternative_can_cross_a_room_boundary_but_not_a_wall_or_storey():
    nodes, targets, proofs = {}, [], []
    for i, room in enumerate(("entry", "hallway")):
        n = f"g{i}"
        nodes[n] = dict(position=[i, 0., 0.], floor=0, entities=["bed"], regions=[room])
        targets.append(dict(node=n, approach_range_m=.5, approach_quality="near",
                            approach_role="alternative" if i else "primary"))
        proofs.append(dict(node=n, gap_m=.5, method=OFFICIAL_LANDING_METHOD, node_y=0.,
                           support_y=0., floor=0, contact_xyz=[.5, 1., 0.], contact_xz=[.5, 0.]))
    obj = dict(anchor="g0", targets=targets, region="entry")
    regions = {"entry": {"entities": ["bed"]}, "hallway": {"entities": []}}
    raw = dict(geometry=dict(nodes=nodes), semantic=dict(entities={"bed": obj}, regions=regions))
    stage = dict(node="g0", floor_y=0., exported=2, landings=proofs, support_range=[-.45, .45],
                 support_y=0., result="kept", floor_rejections=[], wall_rejections=[])
    audit = dict(near_landing_range_m=1.1, max_landing_range_m=.5, approach_stages={"bed": stage})
    assert validated_bindings(raw, audit, "house") == {("bed", "g0"), ("bed", "g1")}
    for key in ("wall_rejections", "floor_rejections"):
        stage[key].append("g1")
        with pytest.raises(ValueError, match="house/bed/g1"):
            validated_bindings(raw, audit, "house")
        stage[key].clear()
    nodes["g1"]["position"][1] = proofs[1]["node_y"] = 3.
    with pytest.raises(ValueError, match="house/bed/g1"):
        validated_bindings(raw, audit, "house")
