import tempfile
import unittest
from math import sin,cos,radians
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collections import Counter
from cognitive_vln.reasoning.semantic_keyframes import SemanticKeyframes
from cognitive_vln.reasoning.replay_objects import cached_sam_detection


def camera(x=0,y=1.25,angle=0):
    a=radians(angle)/2
    return {"position":[x,y,0],"rotation_xyzw":[0,sin(a),0,cos(a)]}


class Keyframes(unittest.TestCase):
    def test_straight_transit_reduces_near_duplicate_views(self):
        sampler=SemanticKeyframes()
        depth=np.ones((32,32))*3
        keep=[sampler.keep(camera(x=i*.25),depth) for i in range(100)]
        self.assertEqual(sum(keep),34)

    def test_preserve_new_heading_floor_depth_and_appearance(self):
        sampler=SemanticKeyframes()
        depth=np.ones((32,32))*3
        rgb=np.zeros((16,16,3),dtype=float)
        self.assertTrue(sampler.keep(camera(),depth,rgb))
        self.assertFalse(sampler.keep(camera(.25,angle=10),depth,rgb))
        self.assertTrue(sampler.keep(camera(.25,angle=30),depth,rgb))
        self.assertTrue(sampler.keep(camera(.25,2.6,30),depth,rgb))
        self.assertTrue(sampler.keep(camera(.25,angle=10),depth+1,rgb))
        self.assertTrue(sampler.keep(camera(.25,angle=10),depth,np.ones_like(rgb)))

    def test_quaternion_sign_and_priority(self):
        sampler=SemanticKeyframes()
        depth=np.ones((16,16))
        self.assertTrue(sampler.keep(camera(),depth))
        q=camera();q["rotation_xyzw"]=[-v for v in q["rotation_xyzw"]]
        self.assertFalse(sampler.keep(q,depth))
        self.assertTrue(sampler.keep(camera(.30),depth,priority=True))

    def test_cache_exact_image_and_model_identity(self):
        calls=[]
        worker=SimpleNamespace(meta={"backend":"sam31","weights_sha256":"a"},
                               call=lambda request: calls.append(request) or {"detections":[],"seconds":1.0})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/"a.jpg";image.write_bytes(b"one")
            args={"image":str(image),"classes":["door"],"imgsz":1008}
            stats=Counter()
            self.assertEqual(cached_sam_detection(worker,args,root/"cache",stats),
                             cached_sam_detection(worker,args,root/"cache",stats))
            self.assertEqual(len(calls),1)
            self.assertEqual(stats["cache_hits"],1)
            image.write_bytes(b"two")
            cached_sam_detection(worker,args,root/"cache",stats)
            worker.meta["weights_sha256"]="b"
            cached_sam_detection(worker,args,root/"cache",stats)
            cached_sam_detection(worker,{**args,"classes":["window"]},root/"cache",stats)
            self.assertEqual(len(calls),4)
