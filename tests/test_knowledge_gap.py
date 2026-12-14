from cognitive_vln.semantic.knowledge_gap import detect_knowledge_gaps,gap_report

def test_gap_candidates_are_existing_safe_stations():
    data={"geometry":{"nodes":{"a":{"navigation_attributes":{"can_stop":True}},
        "b":{"navigation_attributes":{"can_stop":False}}},"edges":{"a>b":{"from":"a","to":"b"}}},
        "semantic":{"regions":{"r":{"category":"unknown","nodes":["a","b","invented"],"evidence_refs":[]}},
        "entities":{"s":{"region":"r","status":"uncertain","targets":[{"node":"invented"}]}},
        "portals":{"p":{"connections":["r","other"],"binding_status":"semantic_only","evidence_refs":[]}}}}
    gaps=detect_knowledge_gaps(data,{})
    assert gaps["region:r:semantic_evidence_incomplete"]["candidate_nodes"]==["a"]
    assert gaps["approach:s:no_existing_approach_station"]["candidate_nodes"]==["a"]
    assert gaps["portal:p:crossing_geometry_unverified"]["candidate_status"]=="requires_live_path_and_safety_validation"
    assert gap_report(gaps)["active_observation"] is False

def test_confirmed_entity_with_valid_approach_is_not_gap():
    data={"geometry":{"nodes":{"a":{},"b":{}},"edges":{"a>b":{"from":"a","to":"b"}}},
        "semantic":{"regions":{"r":{"category":"bedroom","nodes":["a"],"evidence_refs":["f:front"]}},
        "entities":{"s":{"region":"r","status":"confirmed","targets":[{"node":"a"}]}}}}
    assert detect_knowledge_gaps(data,{"f:front":{}})=={}
