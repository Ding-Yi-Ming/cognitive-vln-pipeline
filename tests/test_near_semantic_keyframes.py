import unittest
import numpy as np
from cognitive_vln.reasoning.semantic_keyframes import SemanticKeyframes

CAM={"position":[0,1.25,0],"rotation_xyzw":[0,0,0,1]}
class FullSemanticKeyframesTest(unittest.TestCase):
    def test_far_changes_in_old_capture_config_are_retained(self):
        sampler=SemanticKeyframes.from_mapping({"object_evidence":{"sam31_max_range_m":3.},
            "semantic_keyframes":{"near_only":True}})
        depth=np.full((256,256),5.)
        rgb=np.zeros((32,32,3))
        self.assertTrue(sampler.keep(CAM,depth,rgb))
        changed=rgb.copy(); changed[4:6,4:6]=1
        self.assertTrue(sampler.keep(CAM,depth,changed))
        self.assertIsNone(sampler.range_m)
        self.assertFalse(sampler.near_only)

    def test_redundant_full_views_still_probe(self):
        sampler=SemanticKeyframes(probe_every=2,max_probes=1)
        depth=np.full((256,256),5.)
        rgb=np.zeros((32,32,3))
        self.assertTrue(sampler.keep(CAM,depth,rgb))
        self.assertFalse(sampler.keep(CAM,depth,rgb))
        self.assertTrue(sampler.keep(CAM,depth,rgb))
        self.assertEqual(sampler.last_reason,"coverage_probe")
        self.assertFalse(sampler.keep(CAM,depth,rgb))
