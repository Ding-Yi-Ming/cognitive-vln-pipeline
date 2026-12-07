"""Mixed-instance repair must rebuild measured geometry and revalidate visually."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, FIELD, decode_surface, encode_surface
from cognitive_vln.v3.instance_labeler import freeze_instances, load_frozen, apply_labels
from cognitive_vln.v3.landmark_mapping import annotate_landmarks, VALIDATION_PROMPT, landmark_extent
from cognitive_vln.v3.mixed_instance_recovery import prepare, apply
from test_observation_repair import make_row


def contaminated():
    row = make_row()
    # Majority object plus unrelated above-surface cells and a distant mask.
    v = row["attributes"][-1]["values"]
    pts = np.array([[x*.025 + 4., y*.025, 4.] for x in range(12) for y in range(12)])
    v.update({GRAPH_FIELD: encode_surface(pts, GRAPH_VOXEL_M),
              "center_xyz": pts.mean(0).tolist(), "bounds_xyz": [pts.min(0).tolist(), pts.max(0).tolist()]})
    return row


class MixedRecoveryTests(unittest.TestCase):
    def test_measured_subset_replay(self):
        row = contaminated()
        original = deepcopy(row)
        plan, clean = prepare(row)
        self.assertEqual(row, original)
        self.assertEqual(clean, apply(row, plan))
        self.assertEqual(plan["after_count"], 7)
        self.assertLess(landmark_extent(clean)["size_xyz_m"][1], .4)
        self.assertNotIn(row["attributes"][-1]["frame"], clean["views"])
        old = {o["frame"]: o["values"] for o in row["attributes"]}
        for o in clean["attributes"]:
            self.assertTrue(decode_surface(o["values"][GRAPH_FIELD]) <= decode_surface(old[o["frame"]][GRAPH_FIELD]))
            self.assertTrue(decode_surface(o["values"][FIELD]))
        bad = deepcopy(plan)
        bad["retained_surfaces"][0][GRAPH_FIELD] = row["attributes"][-1]["values"][GRAPH_FIELD]
        with self.assertRaisesRegex(ValueError, "not original measured"):
            apply(row, bad)

    def test_repeated_camera_and_two_distinct_clusters_are_not_recovered(self):
        row = contaminated()
        for o in row["attributes"]:
            o["values"]["camera_xyz"] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, "independent camera"):
            prepare(row)
        row = make_row()
        for i,o in enumerate(row["attributes"]):
            v = o["values"]
            v["camera_xyz"] = [i*.3, 1, 1]
            if i >= 4:
                pts = np.array([[x*.025+4, y*.025, 4.] for x in range(12) for y in range(12)])
                v[GRAPH_FIELD] = encode_surface(pts, GRAPH_VOXEL_M)
        with self.assertRaisesRegex(ValueError, "no unique"):
            prepare(row)

    def test_dominant_cluster_keeps_residual_auditable(self):
        row = make_row()
        clean = deepcopy(row["attributes"][1])
        row["attributes"] += [deepcopy(clean) for _ in range(4)]
        for i, o in enumerate(row["attributes"]):
            o["frame"] = f"f{i}:front"
            v = o["values"]
            v["camera_xyz"] = [i*.3, 1, 1]
            if i >= 9:
                pts = np.array([[x*.025+4, y*.025, 4.] for x in range(12) for y in range(12)])
                v[GRAPH_FIELD] = encode_surface(pts, GRAPH_VOXEL_M)
        row["views"] = [o["frame"] for o in row["attributes"]]
        plan, repaired = prepare(row)
        self.assertEqual(plan["after_count"], 9)
        self.assertEqual([c["independent_positions"] for c in plan["spatial_clusters"]], [9, 3])
        self.assertEqual({r["index"] for r in plan["removed"]}, {9, 10, 11})
        self.assertEqual(len(row["attributes"]), 12)
        self.assertLess(landmark_extent(repaired)["size_xyz_m"][0], .4)

    def test_only_confirmed_recovery_is_applied(self):
        for retry_result, label, expected_calls, expected in [
            ("confirmed", "sofa", 2, True),
            ("uncertain", "sofa", 2, False),
            ("confirmed", "pillow", 1, False),
        ]:
            with self.subTest(retry_result=retry_result, label=label), TemporaryDirectory() as td:
                root = Path(td)
                photo = root / "photo.jpg"
                Image.new("RGB", (128,128), "white").save(photo)
                row = contaminated()
                for o in row["attributes"]:
                    o["values"].update(proposal_hint=label, discovery_category=label)
                cfg = {"instance_labeling":{"strategy":"landmark", "batch_size":1, "review_views":2,
                        "views_per_instance":4, "arbitration_views":3, "require_gpt_core_review":False}}
                path = freeze_instances({"s":row},lambda r:photo,root,cfg,identity={},metadata={})
                frozen = load_frozen(path)
                class Local:
                    def __init__(self,*a,**kw): self.meta={}
                    def __enter__(self): return self
                    def __exit__(self,*a): pass
                    def call(self,req):
                        return {"text":json.dumps({"s":{"reason":"Several distinct objects appear in outlines.",
                            "category_correct":True,"mask_correct":False,"instance_consistent":False,"suspect_refs":[]}})}
                class Teacher:
                    def __init__(self,*a,**kw): self.calls=0;self.cache_hits=0
                    def json_request(self,prompt,payload,images):
                        self.calls+=1
                        info=payload["entities"]["s"]
                        refs=info["allowed_refs"]
                        if payload["phase"]=="landmark_mixed_recovery":
                            assert "retained_surface_image" in info
                            assert info["extent"]["size_xyz_m"][1]<.4
                            assert row["attributes"][-1]["frame"] not in refs
                            assert len(refs)>=3
                            status=retry_result
                        else: status="uncertain"
                        return {"objects":{"s":{"status":status,"category":label if status=="confirmed" else None,
                            "object_type":"independent_object" if status=="confirmed" else "mixed",
                            "alternative_categories":[],"evidence_refs":refs,
                            "visual_cues":{r:"visible physical seat" for r in refs},
                            "issues":[] if status=="confirmed" else ["mixed_instances"],"remove_refs":{}}}}
                    def accept_review(self,*a): pass
                    def reject_review(self,*a): pass
                audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
                self.assertEqual(audit["gpt_calls"],expected_calls,audit)
                self.assertEqual("s" in apply_labels(frozen,audit),expected,audit)
                self.assertEqual("s" in audit["observation_repairs"],expected)
                self.assertEqual(frozen["instances"]["s"],row)
                if expected:
                    self.assertEqual(audit["mixed_instance_recovery"]["s"]["status"],"confirmed")
                    self.assertEqual(len(apply_labels(frozen,audit)["s"]["attributes"]),7)
