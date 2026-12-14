from cognitive_vln.mapping.map_agent import room_policy
from cognitive_vln.mapping.online_spatial_verification import verify_online_spatial
import pytest

def test_room_policy_validates_dependencies():
    assert all(room_policy({}).values())
    assert not any(room_policy({"room_exploration":dict(landmark_discovery=False,room_sufficiency=False,active_observation=False,online_perception=False)}).values())
    with pytest.raises(ValueError):room_policy({"room_exploration":{"room_sufficiency":False}})

def test_historical_portal_evidence_never_proves_traversal(tmp_path):
    state={"working_portals":{"portal":{"threshold_pixels":{"original:front":[.5,.5]}}},"working_regions":{},
           "evidence_index":{"original:front":{"source":"matterport3d_original_rgbd","rgb_sha256":"a","depth_sha256":"b","camera_pose_world":{},"camera_intrinsics":{}}}}
    result=verify_online_spatial(state,{"tool":"portal_verification","target_portal_ids":["portal"],"frame_refs":["original:front"]},tmp_path,{})
    assert result["status"]=="unresolved"
    assert result["spatial_checks"]["portal"]["geometry_status"]=="pending"
    assert result["spatial_checks"]["portal"]["motion_status"]=="unknown"
