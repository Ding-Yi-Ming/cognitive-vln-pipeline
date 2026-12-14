from cognitive_vln.mapping.knowledge_acquisition import inspection_plans

def test_gap_plans_do_not_use_unknown_edges_or_forbidden_stations():
    graph={"nodes":{"a":{},"b":{},"c":{},"d":{"navigation_attributes":{"can_stop":False}}},
           "edges":{"ab":{"from":"a","to":"b","length_m":1.,"status":"geometry_verified"},
                    "bc":{"from":"b","to":"c","length_m":1.,"status":"unknown"},
                    "bd":{"from":"b","to":"d","length_m":1.,"status":"geometry_verified"}}}
    gaps={"g":{"status":"pending","candidate_nodes":["b","c","d"]},
          "unreachable":{"status":"pending","candidate_nodes":["c"]}}
    plans=inspection_plans(graph,gaps,"a")
    assert plans["g"]["candidates"]==[{"gap_id":"g","target_node":"b","distance_m":1.,
         "geometry_edges":["ab"],"status":"requires_live_validation"}]
    assert plans["unreachable"]["status"]=="blocked_no_verified_route"
    assert inspection_plans(graph,gaps,"a",max_distance_m=.5)["g"]["candidates"]==[]
