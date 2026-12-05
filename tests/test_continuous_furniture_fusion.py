"""Regression tests for connected furniture with partial RGB-D masks."""
from copy import deepcopy
import unittest

import numpy as np

from cognitive_vln.pipeline.object_fusion import evidence_policy
from cognitive_vln.pipeline.spatial_dedup import (
    consolidate_spatial_entities, continuous_furniture_replay_match,
)


def entity(label, bounds, name, *, labels=None, frames=None, status=None):
    center = np.mean(bounds, axis=0).tolist()
    labels = labels or [label, label]
    frames = frames or [f"{name}-{i}" for i in range(len(labels))]
    return {
        "source": "sam31_rgbd", "kind": "landmark", "category": label,
        "position": center, "confidence": .8, "status": status,
        "views": frames, "evidence_refs": frames, "anchors": [name],
        "attributes": [
            {"frame": frame, "values": {
                "category": category, "bounds_xyz": bounds, "center_xyz": center,
                "polygon": [[.1, .1], [.4, .1], [.4, .4], [.1, .4]],
                "mask_pixels": 100, "depth_supported_pixels": 80,
                "confidence": .8, "camera_xyz": [center[0]+i, 1.5, center[2]+1],
            }}
            for i, (frame, category) in enumerate(zip(frames, labels))
        ],
    }


def bbox(x0, x1, z0=0., z1=1., y0=.15, y1=.8):
    return [[x0, y0, z0], [x1, y1, z1]]


class ContinuousFurnitureTests(unittest.TestCase):
    def setUp(self):
        self.policy = evidence_policy({})

    def merge(self, rows):
        return consolidate_spatial_entities(rows, self.policy)

    def test_sectional_sofa_merges_across_endpoints_and_keeps_every_mask(self):
        # Based on the long, bent sofa failure: endpoints do not overlap and
        # are >2m apart, but overlapping partial observations bridge them.
        original = {
            "a": entity("sofa", bbox(0., 1.3, 0., 1.1), "a"),
            "b": entity("sofa", bbox(.7, 2.3, .4, 1.4), "b"),
            "c": entity("sofa", bbox(1.8, 3.2, .6, 1.8), "c"),
            "independent": entity("sofa", bbox(2.6, 3.5, 2.05, 2.9), "d"),
        }
        for mapping in (original, dict(reversed(list(original.items())))):
            rows = deepcopy(mapping)
            audit = self.merge(rows)
            self.assertEqual(audit["continuous_furniture_merge_count"], 2)
            self.assertEqual(set(rows), {"a", "independent"})
            self.assertEqual(rows["a"]["merged_entity_ids"], ["a", "b", "c"])
            self.assertEqual(len(rows["a"]["attributes"]), 6)
            self.assertEqual(len(rows["a"]["views"]), 6)
            self.assertEqual(set(rows["a"]["anchors"]), {"a", "b", "c"})

    def test_adjacent_disjoint_furniture_is_not_merged_even_within_40cm(self):
        rows = {
            "a": entity("sofa", bbox(0., .14), "a"),
            "b": entity("sofa", bbox(.21, .35), "b"),
        }
        self.assertEqual(self.merge(rows)["removed_entities"], 0)

    def test_same_view_disjoint_masks_veto_transitive_merge(self):
        rows = {
            "a": entity("sofa", bbox(0., 1.2), "a", frames=["shared", "a1"]),
            "b": entity("sofa", bbox(.65, 2.3), "b"),
            "c": entity("sofa", bbox(1.8, 3.), "c", frames=["shared", "c1"]),
        }
        rows["c"]["attributes"][0]["values"]["polygon"] = [[.6,.1],[.9,.1],[.9,.4],[.6,.4]]
        audit = self.merge(rows)
        self.assertEqual(len(rows), 2)
        self.assertGreaterEqual(audit["blocked_distinct_count"], 1)

    def test_whole_component_span_prevents_unbounded_chaining(self):
        rows = {str(i): entity("sofa", bbox(i*.9, i*.9+1.5), str(i)) for i in range(7)}
        self.merge(rows)
        self.assertGreater(len(rows), 1)
        for row in rows.values():
            b = np.array([o["values"]["bounds_xyz"] for o in row["attributes"]])
            width = b[:, 1, :].max(axis=0) - b[:, 0, :].min(axis=0)
            self.assertLessEqual(float(np.linalg.norm(width[[0, 2]])), 4.8)

    def test_single_frame_or_reflection_cannot_extend_sofa(self):
        for singleton in (True, False):
            rows = {
                "a": entity("sofa", bbox(0., 1.5), "a"),
                "b": entity("sofa", bbox(1., 2.5), "b",
                            labels=["sofa"] if singleton else ["sofa", "sofa"]),
            }
            if not singleton:
                for obs in rows["b"]["attributes"]:
                    obs["values"]["possible_reflection"] = True
            self.assertEqual(self.merge(rows)["removed_entities"], 0)

    def test_ambiguous_sofa_fragment_attaches_but_confirmed_bed_does_not(self):
        rows = {
            "sofa": entity("sofa", bbox(0., 2.2), "a"),
            "wrong_bed": entity("bed", bbox(1.1, 2.5), "b",
                                labels=["sofa", "sofa", "sofa", "bed"]),
            "true_bed": entity("bed", bbox(1.1, 2.5), "c", status="confirmed",
                               labels=["sofa", "sofa", "sofa", "bed"]),
        }
        result = self.merge(rows)
        self.assertEqual(result["ambiguous_sofa_merge_count"], 1)
        self.assertEqual(set(rows), {"sofa", "true_bed"})
        self.assertEqual(rows["sofa"]["category"], "sofa")

    def test_ambiguous_fragment_cannot_bridge_independent_sofas(self):
        rows = {
            "a": entity("sofa", bbox(0., 1.2), "a"),
            "b": entity("sofa", bbox(1.8, 3.), "b"),
            "alias": entity("bed", bbox(.15, 2.85), "c",
                            labels=["sofa", "sofa", "sofa", "bed"]),
        }
        result = self.merge(rows)
        self.assertEqual(result["ambiguous_sofa_merge_count"], 0)
        self.assertEqual(len(rows), 3)

    def test_bed_uses_depth_backed_fragment_merge(self):
        rows = {"a": entity("bed", bbox(0., 1.4, 0., 1.8), "a"),
                "b": entity("bed", bbox(.8, 2.2, 0., 1.8), "b")}
        self.assertEqual(self.merge(rows)["continuous_furniture_merge_count"], 1)
        self.assertEqual(len(rows), 1)

    def test_reviewed_sofa_matches_new_larger_footprint_despite_center_shift(self):
        old = entity("sofa", bbox(0., 1.1), "old")
        prior = {"category": "sofa", "detections": old["attributes"]}
        item = entity("sofa", bbox(.3, 3.4), "new")
        independent = entity("sofa", bbox(3.6, 4.5), "independent")
        self.assertGreater(np.linalg.norm(np.array(item["position"])-old["position"]), 1.0)
        self.assertTrue(continuous_furniture_replay_match(item, prior, self.policy))
        self.assertFalse(continuous_furniture_replay_match(independent, prior, self.policy))

    def test_replay_extends_confirmed_mask_evidence_without_duplicating_identity(self):
        from cognitive_vln.v3.replay_objects import _extend_reviewed_furniture
        from types import SimpleNamespace
        old = entity("sofa", bbox(0., 1.1), "old", frames=["f0:left", "f1:left"])
        obj = {"name": "reviewed_sofa", "category": "sofa", "status": "confirmed",
               "position": old["position"], "detections": deepcopy(old["attributes"]),
               "evidence_refs": old["views"], "confidence": .92,
               "views": [{"frame": f, "node": "old"} for f in old["views"]]}
        item = entity("sofa", bbox(.3, 3.4), "new", frames=["f2:left", "f3:left"])
        item["attributes"].extend(deepcopy(old["attributes"]))
        observer = SimpleNamespace(viewpoint=lambda ref, pos: {"frame": ref, "node": "new"})
        for _ in range(2):
            _extend_reviewed_furniture(obj, item, "new", observer)
            self.assertEqual(len(obj["detections"]), 4)
            self.assertEqual(len(obj["views"]), 4)
            self.assertEqual(obj["status"], "confirmed")
            self.assertEqual(obj["category"], "sofa")
            self.assertEqual(obj["confidence"], .92)
            self.assertEqual(obj["position"], old["position"])
            self.assertEqual(obj["merged_entity_ids"], ["resolution_new"])

    def test_other_categories_keep_40cm_behavior(self):
        rows = {"a": entity("chair", bbox(0., .3), "a"),
                "b": entity("chair", bbox(.35, .65), "b")}
        self.assertEqual(self.merge(rows)["removed_entities"], 1)


if __name__ == "__main__":
    unittest.main()
