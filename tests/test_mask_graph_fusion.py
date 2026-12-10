"""Regression tests for the actual mask-graph consensus/containment algorithm."""
import copy
import unittest

import numpy as np

from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.object_fusion import evidence_policy
from cognitive_vln.pipeline.surface_voxels import FIELD, GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface, voxel_centers, decode_surface
from cognitive_vln.pipeline.world import World
from cognitive_vln.sam31_detector import UNLABELED


def patch(x):
    return np.array([[x+i*.05+.012, j*.05+.012, .012] for i in range(8) for j in range(5)])


def row(ref, pts, hint=None, index=None):
    center=np.mean(pts,axis=0).tolist()
    data={"category":UNLABELED,"center_xyz":center,"bounds_xyz":[pts.min(axis=0).tolist(),pts.max(axis=0).tolist()],
          "confidence":.9,"mask_pixels":len(pts),"depth_supported_pixels":len(pts),
          FIELD:encode_surface(pts),"camera_xyz":[0.,1.,2.]}
    if hint:
        data.update(landmark_proposal=True, discovery_category=hint)
    if index is not None:
        data["discovery_instance"]=index
    return {"source":"sam31_rgbd","kind":"landmark","category":UNLABELED,
            "position":center,"views":[ref],"evidence_refs":[ref],"anchors":[],
            "attributes":[{"frame":ref,"values":data}],"confidence":.9}


class MaskGraphFusionTests(unittest.TestCase):
    def test_far_separated_fragments_join_via_two_whole_view_masks(self):
        a,b=patch(0.),patch(1.4)
        full=np.vstack([a,b])
        entries={"a":row("a",a),"b":row("b",b),"c":row("c",full),"d":row("d",full)}
        stats=consolidate_mask_graph(entries,evidence_policy({}))
        self.assertEqual(len(entries),1)
        self.assertEqual(stats["undersegment_removed"],0)
        self.assertEqual(len(next(iter(entries.values()))["views"]),4)
        self.assertGreater(abs(a.mean(axis=0)[0]-b.mean(axis=0)[0]),.5)
        self.assertGreater(stats["surface_merge_count"],0)

    def test_two_close_instances_have_no_common_containing_mask(self):
        a,b=patch(0.),patch(.45)
        rows={f"{k}{i}":row(str(i),p) for i in range(3) for k,p in (("a",a),("b",b))}
        stats=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(len(rows),2)
        self.assertEqual(stats["undersegment_removed"],0)
        self.assertEqual(sorted(len(r["views"]) for r in rows.values()),[3,3])

    def test_bad_bridge_removed_by_repeated_split_observations(self):
        a,b=patch(0.),patch(.45)
        rows={f"{k}{i}":row(str(i),p) for i in range(3) for k,p in (("a",a),("b",b))}
        rows["bad"]=row("bridge",np.vstack([a,b]))
        stats=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(stats["undersegment_removed"],1)
        self.assertEqual(len(rows),2)
        self.assertEqual(stats["undersegment_observations"][0]["id"],"bad")

    def test_unmeasured_and_reflected_are_never_merged(self):
        p=patch(0)
        rows={"a":row("1",p),"b":row("2",p),"c":row("3",p)}
        rows["b"]["attributes"][0]["values"]["possible_reflection"]=True
        del rows["c"]["attributes"][0]["values"][FIELD]
        stats=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(len(rows),3)
        self.assertEqual(stats["missing_surface"],2)

    def test_incompatible_qwen_hints_veto_even_when_surfaces_match(self):
        p=patch(0)
        rows={"a":row("a",p,"sofa"),"b":row("b",p,"pillow")}
        stats=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(len(rows),2)
        self.assertGreater(stats["blocked_distinct_count"],0)

    def test_fine_voxel_grid_and_raw_world_integration(self):
        world=World("test",{"cell_m":.1,"floor_bin_m":.48},
                    {"radius_m":.1})
        p=patch(0)
        for ref in ("a","b"):
            data=row(ref,p)["attributes"][0]["values"]
            data[GRAPH_FIELD]=encode_surface(p,GRAPH_VOXEL_M)
            world.entity(UNLABELED,"landmark",ref,data["center_xyz"],"sam31_rgbd",.9, data)
        self.assertEqual(len(world.entities),2)
        audit=consolidate_mask_graph(world.entities,world.object_policy)
        self.assertEqual(len(world.entities),1)
        self.assertEqual(audit["surface_resolution_m"],GRAPH_VOXEL_M)
        self.assertTrue(np.isfinite(voxel_centers(decode_surface(data[GRAPH_FIELD]),GRAPH_VOXEL_M)).all())

    def test_world_detect_produces_fine_measured_graph_surfaces(self):
        world=World("test",{"cell_m":.1,"floor_bin_m":.48},
                    {"radius_m":.1,"depth_max_m":10.})
        cam={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
             "fx":32.,"fy":32.,"cx":31.5,"cy":31.5,"width":64,"height":64}
        mask={"category":UNLABELED,"confidence":.9,"polygon":[[.25,.25],[.75,.25],[.75,.75],[.25,.75]],
              "landmark_proposal":True,"proposal_source":"text","proposal_hint":"sofa"}
        for ref in ("f001:front","f002:front"):
            world.detect({"detections":[mask]},ref,np.full((64,64),1.5),cam,None,rgb_size=(64,64))
        self.assertEqual(len(world.entities),2)
        self.assertTrue(all(r["attributes"][0]["values"].get(GRAPH_FIELD) for r in world.entities.values()))
        audit=consolidate_mask_graph(world.entities,world.object_policy)
        self.assertEqual(audit["after"],1)

    def test_representative_view_prefers_complete_measured_surface(self):
        from cognitive_vln.reasoning.instance_labeler import representative_observations
        from cognitive_vln.reasoning.landmark_mapping import landmark_extent
        a,b=patch(0),patch(1.4)
        partial=row("close",a)["attributes"][0]
        whole=row("far",np.vstack([a,b]))["attributes"][0]
        for obs,p,n in [(partial,a,20000),(whole,np.vstack([a,b]),500)]:
            obs["values"].update({GRAPH_FIELD:encode_surface(p,GRAPH_VOXEL_M),
                "polygon":[[.2,.2],[.8,.2],[.8,.8],[.2,.8]],
                "depth_supported_pixels":n,"mask_pixels":n})
        obj={"attributes":[partial,whole],"views":["close","far"]}
        self.assertEqual(representative_observations(obj)[0][0],"far")
        self.assertGreater(landmark_extent(obj)["size_xyz_m"][0],1.4)

    def test_stale_configuration_cannot_select_old_algorithm(self):
        world=World("test",{"cell_m":.1,"floor_bin_m":.48,"instance_fusion_method":"legacy"},
                    {"radius_m":.1})
        p=patch(0)
        for ref in ("a","b"):
            data=row(ref,p)["attributes"][0]["values"]
            world.entity(UNLABELED,"landmark",ref,data["center_xyz"],"sam31_rgbd",.9,data)
        self.assertEqual(len(world.entities),2)
        audit=consolidate_mask_graph(world.entities,world.object_policy)
        self.assertEqual(audit["method"],"maskclustering")
        self.assertEqual(audit["after"],1)

    def test_empty_graph_retains_unrelated_entities(self):
        rows={"room":{"source":"teacher","kind":"room"},
              "other":{"source":"yoloe_rgbd","kind":"landmark"}}
        prior=copy.deepcopy(rows)
        audit=consolidate_mask_graph(rows,evidence_policy({}))
        self.assertEqual(rows,prior)
        self.assertEqual(audit["observations"],0)

    def test_prefused_rows_fail_closed(self):
        r=row("a",patch(0))
        r["attributes"].append(copy.deepcopy(r["attributes"][0]))
        with self.assertRaises(ValueError):
            consolidate_mask_graph({"a":r},evidence_policy({}))

if __name__=="__main__":
    unittest.main()
