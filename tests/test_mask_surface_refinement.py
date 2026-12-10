import unittest
import numpy as np

from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.mask_surface_refinement import density_components, refine_cluster, point_consensus, statistical_cleanup
from cognitive_vln.pipeline.object_fusion import evidence_policy
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, decode_surface, encode_surface, voxel_centers
from test_mask_graph_fusion import row


def patch(x, n=12, m=10):
    pts=np.array([[x+.025*i+.0125, .025*j+.0125, .0125]
                  for i in range(n) for j in range(m)])
    return decode_surface(encode_surface(pts, GRAPH_VOXEL_M))


def refine(pts):
    return refine_cluster(range(len(pts)), pts, pts, list(range(len(pts))), {}, set(), GRAPH_VOXEL_M)


class SurfaceRefinementTests(unittest.TestCase):
    def test_far_pollution_removed_from_multiview_bed(self):
        body=patch(0)
        floor=patch(8, 4, 4)
        points=[body,body,body|floor]
        groups,audit=refine(points)
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0][1],body)
        self.assertEqual(audit["fragment_removed"],len(floor))

    def test_two_independent_components_not_dominated_by_larger_one(self):
        a,b=patch(0),patch(2, 6, 6)
        groups,_=refine([a,a,a,a,b,b,a|b])
        self.assertEqual({frozenset(p) for _,p,_ in groups},{a,b})
        self.assertEqual(sorted(len(m) for m,_,_ in groups),[2,5])

    def test_repeated_whole_view_preserves_disconnected_surface(self):
        a,b=patch(0),patch(2)
        groups,_=refine([a,b,a|b,a|b])
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0][1],a|b)

    def test_single_observation_never_dropped_or_split(self):
        a,b=patch(0),patch(2,2,2)
        groups,_=refine([a|b])
        self.assertEqual(groups,[([0],a|b,False)])

    def test_single_independent_candidate_preserved_for_review(self):
        a,b=patch(0),patch(2,4,4)
        groups,_=refine([a,a,a|b,b])
        self.assertEqual(len(groups),2)
        self.assertTrue(next(pending for _,p,pending in groups if p==b))

    def test_point_filter_needs_observed_other_mask_not_missing_views(self):
        a=patch(0)
        cell=next(iter(a))
        p=[a,a-{cell}]
        owners={cell:((0,0),(2,9),(3,9),(4,9))}
        kept,removed,_=point_consensus([0,1],p,p,[0,1],owners,{0,1,2,3,4})
        self.assertNotIn(cell,kept)
        self.assertEqual(removed,{cell})
        kept,removed,_=point_consensus([0,1],p,p,[0,1],{},set(range(10)))
        self.assertEqual(kept,a); self.assertFalse(removed)

    def test_repeated_camera_location_does_not_certificate_negative_votes(self):
        a=patch(0); cell=next(iter(a)); p=[a,a-{cell}]
        owners={cell:((0,0),(2,9),(3,9),(4,9))}
        positions={i:[0.,0.,0.] for i in range(5)}
        kept,removed,_=point_consensus([0,1],p,p,[0,1],owners,{0,1,2,3,4},positions)
        self.assertEqual(kept,a); self.assertFalse(removed)
        positions[4]=[1.,0.,0.]
        kept,removed,_=point_consensus([0,1],p,p,[0,1],owners,{0,1,2,3,4},positions)
        self.assertEqual(removed,{cell})

    def test_statistical_filter_preserves_repeat_supported_points(self):
        a=patch(0,20,20); tail=patch(2,1,1)
        p=[a,a,a|tail]
        kept,n=statistical_cleanup(range(3),a|tail,p,[0,1,2],.025)
        self.assertEqual(kept,a); self.assertEqual(n,1)
        p=[a,a|tail,a|tail]
        kept,n=statistical_cleanup(range(3),a|tail,p,[0,1,2],.025)
        self.assertEqual(kept,a|tail); self.assertEqual(n,0)

    def test_risk_routes_to_gpt_without_experimental_permanent_hold(self):
        from cognitive_vln.reasoning.landmark_mapping import gpt_review_reasons
        r=row("a",voxel_centers(patch(0),.025))
        r["fusion_geometry_review_required"]=True
        reasons=gpt_review_reasons(r,None,{})
        self.assertIn("fusion_surface_ambiguity",reasons)
        self.assertNotIn("geometry_pending",reasons)

    def test_same_frame_masks_are_not_multiple_component_votes(self):
        a,b=patch(0),patch(2)
        p=[a,a,b,b]
        groups,_=refine_cluster(range(4),p,p,[0,0,1,1],{},set(),GRAPH_VOXEL_M)
        self.assertTrue(all(pending for _,_,pending in groups))

    def test_fusion_rewrites_both_grids_and_preserves_raw_masks(self):
        a=patch(0,20,20); b=patch(8,4,4)
        rows={}
        for i,cells in enumerate([a,a,a|b]):
            xyz=voxel_centers(cells,GRAPH_VOXEL_M)
            r=row(str(i),xyz)
            r["attributes"][0]["values"][GRAPH_FIELD]=encode_surface(xyz,GRAPH_VOXEL_M)
            rows[str(i)]=r
        result=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(len(rows),1)
        r=next(iter(rows.values()))
        merged=set().union(*(decode_surface(o["values"][GRAPH_FIELD]) for o in r["attributes"]))
        self.assertEqual(merged,a)
        self.assertEqual(result["surface_refinement"]["fragment_removed"],len(b))
        edit=result["surface_refinement_edits"][0]
        self.assertEqual(decode_surface(edit["original_observation"]["values"][GRAPH_FIELD]),a|b)
        self.assertLess(r["position"][0],1.0)
        from cognitive_vln.pipeline.mask_graph_fusion import compact_spatial_audit
        self.assertNotIn("surface_refinement_edits",compact_spatial_audit(result))

if __name__=="__main__":
    unittest.main()
