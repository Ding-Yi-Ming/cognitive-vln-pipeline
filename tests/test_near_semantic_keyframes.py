import unittest
import numpy as np
from cognitive_vln.v3.semantic_keyframes import SemanticKeyframes, potentially_near

CAM={"position":[0,1.25,0],"rotation_xyzw":[0,0,0,1]}
class NearSemanticKeyframesTest(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((32,32,3))
        self.changed=self.rgb.copy()
        self.changed[4:6,4:6]=1
        self.depth=np.full((256,256),5.)

    def compare(self, a,b, *, near_only=True, **kwargs):
        sampler=SemanticKeyframes(near_only=near_only,**kwargs)
        self.assertTrue(sampler.keep(CAM,a,self.rgb))
        return sampler.keep(CAM,b,self.changed)

    def test_far_rgb_and_depth_changes_are_redundant(self):
        b=self.depth.copy(); b[32:48,32:48]=7.
        self.assertFalse(self.compare(self.depth,b))
        self.assertTrue(self.compare(self.depth,b,near_only=False))

    def test_near_local_change_is_retained(self):
        a=self.depth.copy(); a[32:48,32:48]=2.
        self.assertTrue(self.compare(a,a))

    def test_new_near_surface_and_disappearing_surface(self):
        a=self.depth.copy(); a[32:48,32:48]=2.
        self.assertTrue(self.compare(self.depth,a))
        self.assertTrue(self.compare(a,self.depth))

    def test_unknown_and_buffered_depth_stay_relevant(self):
        for value in (0.,np.nan,np.inf,3.15):
            a=self.depth.copy(); a[32:48,32:48]=value
            self.assertTrue(self.compare(a,a), str(value))

    def test_subsampled_foreground_and_odd_dimensions(self):
        for shape in ((256,256),(255,257)):
            a=np.full(shape,5.)
            a[35,35]=2.
            self.assertTrue(potentially_near(a,3.25)[4,4])
            self.assertFalse(potentially_near(a,3.25)[0,0])

    def test_probes_remain_and_range_is_configurable(self):
        sampler=SemanticKeyframes.from_mapping({"object_evidence":{"sam31_max_range_m":4.},
            "semantic_keyframes":{"probe_every":2,"max_probes":1}})
        self.assertEqual(sampler.range_m,4.)
        self.assertTrue(sampler.keep(CAM,self.depth,self.rgb))
        self.assertFalse(sampler.keep(CAM,self.depth,self.changed))
        self.assertTrue(sampler.keep(CAM,self.depth,self.changed))
        self.assertEqual(sampler.last_reason,"coverage_probe")
        self.assertFalse(sampler.keep(CAM,self.depth,self.changed))

    def test_large_pose_change_still_kept(self):
        sampler=SemanticKeyframes()
        self.assertTrue(sampler.keep(CAM,self.depth,self.rgb))
        other={**CAM,"position":[1,1.25,0]}
        self.assertTrue(sampler.keep(other,self.depth,self.rgb))

if __name__=="__main__":
    unittest.main()
