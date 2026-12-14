"""Containment candidates only suppress attachments and compatible bodies."""
import unittest

import numpy as np

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.semantic.landmark_geometry import nested_core_pairs, nested_core_merges


def row(cells):
    pts = np.array([(x+.5, .5, .5) for x in cells])*GRAPH_VOXEL_M
    return {"position":[0.,0.,0.], "views":["view1"], "attributes":[
        {"frame":"view1", "values":{GRAPH_FIELD:encode_surface(pts, GRAPH_VOXEL_M),
                                         "camera_xyz":[0.,0.,0.]}}]}


def verdict(category):
    return {"status":"confirmed", "category":category,
            "requires_external_review":False, "issues":[], "suspect_refs":[]}


class NestedAttachmentContainmentTests(unittest.TestCase):
    def candidates(self, shared, small="pillow", large="bed"):
        rows = {"a":row(range(20)),
                "b":row(list(range(shared))+list(range(100,200)))}
        labels = {"a":small, "b":large}
        result = {k:verdict(c) for k,c in labels.items()}
        return rows, result, nested_core_pairs(rows, labels)

    def test_verified_pillow_at_80_percent_becomes_subordinate(self):
        rows, result, pairs = self.candidates(16)
        self.assertEqual(len(pairs),1)
        result, merges=nested_core_merges(rows,result,pairs,{"b"}, set())
        self.assertEqual(result["a"]["subordinate_of"],"b")
        self.assertEqual(merges["a"]["relation"],"attachment")
        self.assertEqual(merges["a"]["observation_keys"],[])
        self.assertTrue(merges["a"]["preserve_reference"])
        self.assertEqual(result["b"]["status"],"confirmed")

    def test_below_80_does_not_suppress(self):
        rows, result, pairs = self.candidates(15)
        self.assertFalse(pairs)

    def test_sink_and_wall_lamp_keep_core_identity(self):
        for small,large in (("sink","counter"),("wall lamp","sofa")):
            with self.subTest(small=small):
                rows,result,pairs=self.candidates(18,small,large)
                # The unified 80% pass records a geometric pair. Only the
                # identity decision can suppress an independent landmark.
                pair, = pairs.values()
                self.assertFalse(pair["attachment"])
                self.assertEqual(pair["target_surface_fraction"], .9)
                updated,merges=nested_core_merges(rows,result,pairs,{"b"},set())
                self.assertFalse(merges)
                self.assertEqual(updated, result)

    def test_compatible_furniture_is_identity_not_attachment(self):
        rows,result,pairs=self.candidates(16,"chair","sofa")
        updated,merges=nested_core_merges(rows,result,pairs,{"b"},set())
        self.assertEqual(merges["a"]["relation"],"identity")
        self.assertEqual(updated["a"]["duplicate_of"],"b")
        self.assertNotIn("subordinate_of",updated["a"])

    def test_unverified_carrier_never_suppresses_but_multiple_valid_do(self):
        rows,result,pairs=self.candidates(16)
        self.assertFalse(nested_core_merges(rows,result,pairs,set(),set())[1])
        rows["c"]=row(list(range(17))+list(range(250,350)))
        result["c"]=verdict("bed")
        pairs=nested_core_pairs(rows,{k:v["category"] for k,v in result.items()})
        self.assertEqual(nested_core_merges(rows,result,pairs,{"b","c"},set())[1]["a"]["reference"],"c")

    def test_attachment_not_a_physical_identity_and_no_extra_review(self):
        rows,result,pairs=self.candidates(16)
        updated,merges=nested_core_merges(rows,result,pairs,{"b"},{frozenset(("a","b"))})
        self.assertEqual(merges["a"]["relation"],"attachment")
        self.assertNotIn("duplicate_of",updated["a"])


if __name__=="__main__":
    unittest.main()
