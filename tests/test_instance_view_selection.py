"""CPU regressions for the upstream visibility/coverage adapters."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from cognitive_vln.habitat import camera_points
from cognitive_vln.pipeline.instance_view_geometry import visible_projection, spherical_bins, novel_surface
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.v3.instance_view_selection import best_projected_contexts
from cognitive_vln.v3.instance_labeler import freeze_instances,load_frozen
from cognitive_vln.v3.landmark_mapping import (_batch_evidence,compact_validation_context,validation_image_refs,
    proposed_label_evidence,validate_visual_batch)
from test_landmark_mapping import row,checks


def camera(z, rotation=(0.,0.,0.,1.)):
    return dict(position=[0.,0.,z],rotation_xyzw=rotation,width=100,height=100,fx=50.,fy=50.,cx=50.,cy=50.)


def points():
    return np.array([[x*.05+.0125,y*.05+.0125,-1.9875] for x in range(-20,20) for y in range(-8,8)])


def obs(ref,label,pts,clipped=False):
    return {"frame":ref,"values":dict(row("a",label)["attributes"][0]["values"],
        discovery_category=label,proposal_hint=label,mask_pixels=100,depth_supported_pixels=100,
        polygon=[[0. if clipped else .1,.1],[.9,.1],[.9,.9],[.1,.9]],
        **{GRAPH_FIELD:encode_surface(pts,GRAPH_VOXEL_M)})}


def instance(obs_list):
    r=row("a")
    r["views"]=list(dict.fromkeys(o["frame"] for o in obs_list))
    r["attributes"]=obs_list
    return r


class InstanceViewSelectionTests(unittest.TestCase):
    def test_camera_projection_roundtrip_and_occlusion(self):
        for c in [camera(0.),camera(1.,(0.,np.sqrt(.5),0.,np.sqrt(.5)))]:
            u=np.array([10,50,80]);v=np.array([20,50,70]);d=np.array([2.,4.,8.])
            xyz=camera_points(u,v,d,c)
            depth=np.zeros((100,100));depth[v,u]=d
            ix,uv=visible_projection(xyz,c,depth,voxel_m=.025)
            np.testing.assert_array_equal(ix,[0,1,2])
            np.testing.assert_array_equal(uv,np.column_stack((u,v)))
            depth[v[1],u[1]]=1.
            ix,_=visible_projection(xyz,c,depth,voxel_m=.025)
            np.testing.assert_array_equal(ix,[0,2])
        self.assertFalse(spherical_bins(np.zeros((1,3)),np.zeros(3),(32,32)))
        self.assertFalse(novel_surface({1,2},{1,2}))

    def test_many_duplicate_closeups_cannot_outvote_complete_physical_object(self):
        full=points(); partial=full[:80]
        r=instance([obs(f"close:{i}","chair",partial,True) for i in range(20)] +
                   [obs("far:front","sofa",full)])
        p=proposed_label_evidence(r)
        self.assertEqual(p["votes"],{"chair":20,"sofa":1})
        self.assertEqual(p["proposed_category"],"sofa")
        self.assertGreater(p["measured_surface_weights"]["sofa"],p["measured_surface_weights"]["chair"])
        # On a shared frame, the chair cannot inherit the sofa mask's coverage.
        r=instance([obs("same:front","chair",partial),obs("same:front","sofa",full)])
        self.assertEqual(proposed_label_evidence(r)["proposed_category"],"sofa")

    def test_unobserved_far_context_selected_and_never_authorizes_geometry(self):
        full=points()
        r=instance([obs("near:front","sofa",full,True)])
        # Farther than historical 3m, but fully visible. Foreground-occluded
        # and behind-camera views must not become context evidence.
        cams={"near:front":camera(-1.5),"far:front":camera(2.5),
              "occluded:front":camera(2.5),"behind:front":camera(-3.)}
        depths={"near:front":np.full((100,100),.4875),
                "far:front":np.full((100,100),4.4875),
                "occluded:front":np.full((100,100),1.),
                "behind:front":np.full((100,100),1.)}
        selected,audit=best_projected_contexts({"a":r},cams,depths.__getitem__)
        self.assertEqual(selected["a"]["ref"],"far:front")
        self.assertEqual(audit["selected"],1)
        original=deepcopy(r)
        cfg={"instance_labeling":{"strategy":"landmark"}}
        with TemporaryDirectory() as tmp:
            root=Path(tmp);im=root/"rgb.jpg";Image.new("RGB",(100,100),"gray").save(im)
            path=freeze_instances({"a":r},lambda _:im,root,cfg,identity={},metadata={},
                                  view_catalog=(cams,depths.__getitem__))
            frozen=load_frozen(path)
            self.assertEqual(frozen["instances"]["a"],original)
            self.assertEqual(frozen["projection_report"]["saved"],1)
            rec=frozen["evidence"]["a"]["projected_contexts"][0]
            self.assertEqual(rec["ref"],"far:front")
            refs,images,ctx=_batch_evidence(frozen,path,["a"],2,survey=True)
            self.assertEqual(refs["a"],["near:front"])
            compact=compact_validation_context(ctx,{"a":proposed_label_evidence(r)})
            ref,num,_=compact["a"]["projected_contexts"][0]
            self.assertEqual(ref,"far:front")
            mapping=validation_image_refs(compact)
            self.assertNotIn(num,mapping["a"])
            # Projected-context refs, even as model image indices, are not
            # allowed to remove an actual SAM observation or become its ref.
            for suspect in (ref,num):
                valid,bad=validate_visual_batch({"a":checks(suspects=[suspect])},
                    refs,{"a":"sofa"},image_refs=mapping)
                self.assertFalse(valid);self.assertIn("a",bad)
            (path.parent/rec["path"]).write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                load_frozen(path)

    def test_missing_depth_does_not_create_visual_evidence(self):
        r=instance([obs("near:front","sofa",points())])
        selected,audit=best_projected_contexts({"a":r},{"missing:front":camera(0.)},
                                                {}.__getitem__)
        self.assertFalse(selected)
        self.assertEqual(audit["failed_depth_views"][0]["ref"],"missing:front")
