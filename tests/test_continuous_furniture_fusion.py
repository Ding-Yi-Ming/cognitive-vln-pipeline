"""Regression tests for connected furniture with partial RGB-D masks."""
from copy import deepcopy
import unittest

import numpy as np

from cognitive_vln.pipeline.object_fusion import evidence_policy
from cognitive_vln.pipeline.surface_voxels import encode_surface, FIELD
from cognitive_vln.pipeline.spatial_dedup import continuous_furniture_replay_match
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph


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
        # The graph starts with raw observations, not prefused entities.
        raw={}
        for ident, row in rows.items():
            for i, obs in enumerate(row["attributes"]):
                raw[f"{ident}:{i}"]={**row, "views":[obs["frame"]],
                    "evidence_refs":[obs["frame"]], "attributes":[obs]}
        rows.clear()
        rows.update(raw)
        return consolidate_mask_graph(rows, self.policy)

    def test_sectional_boxes_without_surface_are_not_auto_merged(self):
        rows = {"a": entity("sofa", bbox(0.,1.3), "a"),
                "b": entity("sofa", bbox(.7,2.3), "b"),
                "c": entity("sofa", bbox(1.8,3.2), "c")}
        audit = self.merge(rows)
        self.assertEqual(audit["surface_merge_count"], 0)
        self.assertEqual(audit["missing_surface"], 6)
        self.assertEqual(len(rows), 6)

    def test_repeated_measured_surface_merges_and_keeps_masks(self):
        a=entity("sofa", bbox(0.,1.5), "a")
        b=entity("sofa", bbox(.3,1.8), "b")
        points=np.array([[x,.4,z] for x in np.arange(.4,1.4,.05) for z in np.arange(.1,.8,.05)])
        for row in (a,b):
            for obs in row["attributes"]:
                obs["values"][FIELD]=encode_surface(points)
        rows={"a":a,"b":b}
        audit=self.merge(rows)
        self.assertEqual(audit["surface_merge_count"],3)
        self.assertEqual(len(rows),1)
        self.assertEqual(len(next(iter(rows.values()))["attributes"]),4)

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
        self.assertEqual(len(rows), 6)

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
        self.assertEqual(result["surface_merge_count"], 0)
        self.assertEqual(len(rows), 10)

    def test_ambiguous_fragment_cannot_bridge_independent_sofas(self):
        rows = {
            "a": entity("sofa", bbox(0., 1.2), "a"),
            "b": entity("sofa", bbox(1.8, 3.), "b"),
            "alias": entity("bed", bbox(.15, 2.85), "c",
                            labels=["sofa", "sofa", "sofa", "bed"]),
        }
        result = self.merge(rows)
        self.assertEqual(result["surface_merge_count"], 0)
        self.assertEqual(len(rows), 8)

    def test_bed_uses_depth_backed_fragment_merge(self):
        rows = {"a": entity("bed", bbox(0., 1.4, 0., 1.8), "a"),
                "b": entity("bed", bbox(.8, 2.2, 0., 1.8), "b")}
        self.assertEqual(self.merge(rows)["surface_merge_count"], 0)
        self.assertEqual(len(rows), 4)

    def test_reviewed_sofa_matches_new_larger_footprint_despite_center_shift(self):
        old = entity("sofa", bbox(0., 1.1), "old")
        prior = {"category": "sofa", "detections": old["attributes"]}
        item = entity("sofa", bbox(.3, 3.4), "new")
        independent = entity("sofa", bbox(3.6, 4.5), "independent")
        self.assertGreater(np.linalg.norm(np.array(item["position"])-old["position"]), 1.0)
        self.assertFalse(continuous_furniture_replay_match(item, prior, self.policy))
        points=np.array([[x,.4,z] for x in np.arange(.4,1.1,.05) for z in np.arange(.1,.8,.05)])
        for row in (old,item):
            for obs in row["attributes"]:
                obs["values"][FIELD]=encode_surface(points)
        self.assertTrue(continuous_furniture_replay_match(item, prior, self.policy))
        self.assertFalse(continuous_furniture_replay_match(independent, prior, self.policy))

    def test_replay_extends_confirmed_mask_evidence_without_duplicating_identity(self):
        from cognitive_vln.reasoning.replay_objects import _extend_reviewed_furniture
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

    def test_other_categories_require_measured_surface(self):
        rows = {"a": entity("chair", bbox(0., .3), "a"),
                "b": entity("chair", bbox(.35, .65), "b")}
        self.assertEqual(self.merge(rows)["removed_entities"], 0)


if __name__ == "__main__":
    unittest.main()
