"""CPU regression tests for adaptive original-photo selection."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from cognitive_vln.mapping.original_photo_selection import (
    appearance_profile, update_appearance_explanation, assign_unique, select_adaptive)


def camera(x=0.):
    return {"width":64,"height":64,"fx":32.,"fy":32.,"cx":31.5,"cy":31.5,
            "position":[x,0.,0.],"rotation_xyzw":[0.,0.,0.,1.]}


def candidate(i,a=.3,b=.3,ready=False,offset=1.2):
    return {"index":i,"photo_id":str(i),"a":a,"b":b,"ca":.9,"cb":.9,
            "dot":1.,"offset":offset,"replace_ready":ready,
            "rank":(ready,True,min(a,b),(a+b)/2,1.,-offset,-i)}


class Photos:
    def __init__(self, folder, positions, colors):
        self.rows=[]
        for i,(x,color) in enumerate(zip(positions,colors)):
            p=Path(folder)/f"{i}.png"
            Image.fromarray(color).save(p)
            self.rows.append({"camera":camera(x),"rgb":p})
    def candidates(self,c,d,**kwargs):
        return [candidate(i) for i in range(len(self.rows))]
    def depth(self,i):
        return np.full((64,64),2.,dtype=np.float32)


class OriginalPhotoSelectionTests(unittest.TestCase):
    def test_global_assignment_avoids_greedy_duplicate(self):
        result=assign_unique([[candidate(0,.9,.9,True),candidate(1,.8,.8,True)],
                              [candidate(0,.7,.7,True)]], lambda r:r["replace_ready"])
        self.assertEqual({i:r["index"] for i,r in result.items()},{0:1,1:0})

    def test_identical_aligned_pixels_are_not_novel(self):
        rgb=np.zeros((64,64,3),np.uint8)
        d=np.full((64,64),2.)
        p=appearance_profile(camera(),d,rgb)
        seen=np.zeros(len(p["world"]),bool);explained=seen.copy()
        update_appearance_explanation(p,p,seen,explained)
        self.assertTrue(seen.all() and explained.all())

    def test_local_rgb_difference_survives_global_color_normalization(self):
        rgb=np.zeros((64,64,3),np.uint8)
        changed=rgb.copy();changed[8:32,8:32,0]=255
        d=np.full((64,64),2.)
        a,b=appearance_profile(camera(),d,changed),appearance_profile(camera(),d,rgb)
        seen=np.zeros(len(a["world"]),bool);explained=seen.copy()
        update_appearance_explanation(a,b,seen,explained)
        self.assertGreater(np.count_nonzero(seen&~explained)/a["count"],.10)

    def test_no_count_cap_on_novel_surfaces(self):
        rgb=np.zeros((64,64,3),np.uint8)
        d=np.full((64,64),2.)
        with TemporaryDirectory() as tmp:
            photos=Photos(tmp,[5.,10.,15.,20.],[rgb]*4)
            slots,extra,report=select_adaptive(photos,[(camera(),d,rgb)])
            self.assertEqual(len(slots),0)
            self.assertEqual(len(extra),4)
            self.assertEqual(report["planned_total_views"],5)

    def test_redundant_candidates_stop_without_count_target(self):
        rgb=np.zeros((64,64,3),np.uint8)
        d=np.full((64,64),2.)
        with TemporaryDirectory() as tmp:
            photos=Photos(tmp,[0.,0.,0.],[rgb]*3)
            slots,extra,report=select_adaptive(photos,[(camera(),d,rgb)])
            self.assertEqual(len(slots)+len(extra),0)
            self.assertEqual(report["planned_total_views"],1)


if __name__=="__main__":
    unittest.main()
