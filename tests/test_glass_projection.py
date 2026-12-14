"""Regression: a distant window cannot join a foreground jamb to a false wall."""
import unittest
import numpy as np
from cognitive_vln.mapping.hazards import glass_boundary, HazardEvidence, detector_marks

CAMERA={"position":[0,1.25,0],"rotation_xyzw":[0,0,0,1],
        "fx":128,"fy":128,"cx":127.5,"cy":127.5}
FOOT=[0,0,0]


def observation(left,right,bottom=208,interior=0):
    mask=np.zeros((256,256),bool)
    mask[80:bottom,112:144]=True
    depth=np.zeros(mask.shape)
    depth[:,103:112]=left
    depth[:,144:153]=right
    depth[mask]=interior
    return mask,depth


class GlassProjection(unittest.TestCase):
    def project(self,left,right,bottom=208,interior=0):
        mask,depth=observation(left,right,bottom,interior)
        audit={}
        return glass_boundary(mask,depth,CAMERA,FOOT,.1,10,audit),audit

    def test_foreground_jamb_and_background_window_not_joined(self):
        cells,audit=self.project(1.4,4.8,200)
        self.assertFalse(cells)
        self.assertEqual(audit["reason"],"incompatible_or_missing_paired_depth")

    def test_floor_reaching_door_retains_barrier(self):
        cells,audit=self.project(2,2,208,4)
        self.assertGreater(len(cells),3)
        self.assertEqual(audit["reason"],"floor_reaching_paired_support")
        self.assertLess(audit["bottom_height_m"],.1)

    def test_slanted_door_still_supported(self):
        cells,audit=self.project(2,2.3,207)
        self.assertGreater(len(cells),3)

    def test_elevated_window_and_clipped_mask_not_floor_boundary(self):
        for bottom,reason in ((150,"not_floor_reaching"),(256,"lower_silhouette_clipped")):
            with self.subTest(bottom=bottom):
                cells,audit=self.project(2,2,bottom)
                self.assertFalse(cells)
                self.assertEqual(audit["reason"],reason)

    def test_front_object_not_glass(self):
        cells,audit=self.project(2,2,208,1)
        self.assertFalse(cells)
        self.assertEqual(audit["reason"],"interior_depth_inconsistent")

    def test_invalid_glass_does_not_create_even_suspected_cells(self):
        _,depth=observation(1.4,4.8,200)
        hazard=HazardEvidence(.1,10)
        mark={"category":"glass","polygon":[[112/255,80/255],[143/255,80/255],
                                             [143/255,199/255],[112/255,199/255]]}
        hazard.observe(0,FOOT,depth,CAMERA,"586:front",mark)
        self.assertEqual(hazard.keys(0),set())
        self.assertEqual(hazard.report()[0]["projection_audit"]["reason"],
                         "incompatible_or_missing_paired_depth")

    def test_window_is_not_glass_door(self):
        response={"detections":[{"category":"window","confidence":.99,
                    "polygon":[[.1,.1],[.2,.1],[.2,.2],[.1,.2]]}]}
        self.assertEqual(detector_marks(response,"front"),[])
