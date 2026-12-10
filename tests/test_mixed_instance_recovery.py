"""Mixed-instance repair must rebuild measured geometry and revalidate visually."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, FIELD, decode_surface, encode_surface
from cognitive_vln.reasoning.instance_labeler import freeze_instances, load_frozen, apply_labels
from cognitive_vln.reasoning.landmark_mapping import annotate_landmarks, VALIDATION_PROMPT, landmark_extent
from cognitive_vln.reasoning.mixed_instance_recovery import prepare, prepare_candidates, apply, projected_evidence, file_record, pose_count
from cognitive_vln.reasoning.cross_category_review import find_conflicts, protect_existing_from_recovery, covered_recovery
from cognitive_vln.reasoning.observation_repair import repaired_rows
from cognitive_vln.reasoning.landmark_mapping import review_mixed_batch
from test_observation_repair import make_row


def add_small_outlier(row):
    base=np.array([[x*.025+.01,y*.025+.01,0.] for x in range(12) for y in range(12)])
    pts=np.vstack((base,base[:36]+[0,2.,0]))
    v=row["attributes"][0]["values"]
    v.update({GRAPH_FIELD:encode_surface(pts,GRAPH_VOXEL_M),
              "center_xyz":pts.mean(0).tolist(),"bounds_xyz":[pts.min(0).tolist(),pts.max(0).tolist()]})


def rgbd_catalog(row, root, depth=2.4875):
    path=root/"depth.npy"
    np.save(path,np.full((128,128),depth,dtype=np.float32))
    cameras={o["frame"]:{"position":o["values"]["camera_xyz"],
              "rotation_xyzw":[0.,0.,0.,1.],"width":128,"height":128,
              "fx":100.,"fy":100.,"cx":63.5,"cy":63.5} for o in row["attributes"]}
    def depth_for(ref):
        return np.load(path)
    depth_for.depth_paths={ref:path for ref in cameras}
    return cameras,depth_for


def contaminated():
    row = make_row()
    add_small_outlier(row)
    for i,o in enumerate(row["attributes"]):
        o["values"]["camera_xyz"] = [.15+(i-3)*.3,.15,2.5]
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

    def test_repeated_camera_fails_but_two_distinct_clusters_are_recovered(self):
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
        candidates=prepare_candidates(row)
        self.assertEqual(len(candidates),2)
        self.assertEqual([plan["after_count"] for plan,_ in candidates],[3,4])
        with self.assertRaisesRegex(ValueError, "multiple independent candidates"):
            prepare(row)

    def test_unequal_clusters_both_recovered_and_auditable(self):
        row = make_row()
        add_small_outlier(row)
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
        candidates=prepare_candidates(row)
        self.assertEqual([plan["after_count"] for plan,_ in candidates], [9,3])
        plan,repaired=candidates[0]
        self.assertEqual([c["independent_positions"] for c in plan["spatial_clusters"]], [9, 3])
        self.assertEqual({r["index"] for r in plan["removed"]}, {9, 10, 11})
        self.assertEqual(len(row["attributes"]), 12)
        self.assertLess(landmark_extent(repaired)["size_xyz_m"][0], .4)
        frozen={"instances":{"s":row}}
        audit={"mixed_recovery_parents":{"s_r01":"s","s_r02":"s"},
               "observation_repairs":{f"s_r{i+1:02d}":p for i,(p,_) in enumerate(candidates)}}
        restored=repaired_rows(frozen,audit)
        self.assertEqual(restored["s"],row)
        for i,(_,expected) in enumerate(candidates):
            self.assertEqual(restored[f"s_r{i+1:02d}"],expected)
        self.assertGreater(abs(restored["s_r02"]["position"][0]-restored["s_r01"]["position"][0]),3.)

    def test_only_confirmed_recovery_is_applied(self):
        for retry_result, label, expected_calls, expected in [
            ("confirmed", "sofa", 2, True),
            ("uncertain", "sofa", 2, False),
            ("confirmed", "pillow", 1, False),
            ("no_depth", "sofa", 1, False),
            ("occluded", "sofa", 1, False),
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
                catalog=rgbd_catalog(row,root,depth=1. if retry_result=="occluded" else 2.4875)
                path = freeze_instances({"s":row},lambda r:photo,root,cfg,identity={},metadata={},
                    view_catalog=None if retry_result=="no_depth" else catalog)
                frozen = load_frozen(path)
                class Local:
                    def __init__(self,*a,**kw): self.meta={}
                    def __enter__(self): return self
                    def __exit__(self,*a): pass
                    def call(self,req):
                        return {"text":json.dumps({"s":{"reason":"Several distinct objects appear in outlines.",
                            "category":label,"mask_correct":False,"instance_consistent":False,"suspect_refs":[]}})}
                class Teacher:
                    def __init__(self,*a,**kw): self.calls=0;self.cache_hits=0
                    def json_request(self,prompt,payload,images):
                        self.calls+=1
                        info=payload["entities"]["s"]
                        refs=info["allowed_refs"]
                        if payload["phase"]=="landmark_mixed_recovery":
                            assert "retained_surface_image" in info
                            assert all(item["role"].startswith("retained_surface_") and item["visible_pixels"]>=12
                                       for item in info["image_layout"])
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

    def test_two_children_are_projected_reviewed_together_and_exported(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            photo=root/"photo.jpg"
            Image.new("RGB",(128,128),"white").save(photo)
            row=make_row()
            base=np.array([[x*.025+.0125,y*.025+.0125,.0125] for x in range(12) for y in range(12)])
            for i,o in enumerate(row["attributes"]):
                shift=0 if i<5 else 2.
                j=i if i<5 else i-5
                # Keep each measured surface at the actual depth of the matching cameras.
                pts=base+[shift,0,0]
                o["values"].update({GRAPH_FIELD:encode_surface(pts,GRAPH_VOXEL_M),
                    "center_xyz":pts.mean(0).tolist(),"bounds_xyz":[pts.min(0).tolist(),pts.max(0).tolist()],
                    "camera_xyz":[shift+.15+(j-1)*.3,.15,2.5]})
            cfg={"instance_labeling":{"strategy":"landmark","batch_size":2,"review_views":2,
                 "views_per_instance":4,"arbitration_views":3,"require_gpt_core_review":False}}
            path=freeze_instances({"s":row},lambda r:photo,root,cfg,identity={},metadata={},
                                  view_catalog=rgbd_catalog(row,root))
            class Local:
                def __init__(self,*a,**kw):self.meta={}
                def __enter__(self):return self
                def __exit__(self,*a):pass
                def call(self,req):
                    return {"text":json.dumps({"s":{"reason":"Two objects in one instance.",
                        "category":"chair","mask_correct":False,"instance_consistent":False,"suspect_refs":[]}})}
            class Teacher:
                def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
                def json_request(self,prompt,payload,images):
                    self.calls+=1
                    recovery=payload["phase"]=="landmark_mixed_recovery"
                    if recovery:
                        assert set(payload["entities"])=={"s_r01","s_r02"}
                    out={}
                    for eid,info in payload["entities"].items():
                        refs=info["allowed_refs"]
                        if recovery:
                            assert len(refs)>=3
                            assert all(item["role"].startswith("retained_surface_") for item in info["image_layout"])
                        out[eid]={"status":"confirmed" if recovery else "uncertain","category":"sofa" if recovery else None,
                            "object_type":"independent_object" if recovery else "mixed","alternative_categories":[],
                            "evidence_refs":refs,"visual_cues":{r:"physical seat" for r in refs},
                            "issues":[] if recovery else ["mixed_instances"],"remove_refs":{}}
                    return {"objects":out}
                def accept_review(self,*a):pass
                def reject_review(self,*a):pass
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            self.assertEqual(audit["gpt_calls"],2,audit["mixed_instance_recovery"])
            self.assertEqual(audit["mixed_recovery_active_count"],2)
            self.assertEqual(audit["mixed_recovery_parents"],{"s_r01":"s","s_r02":"s"})
            frozen=load_frozen(path)
            labelled=apply_labels(frozen,audit)
            self.assertEqual(set(labelled),{"s_r01","s_r02"})
            self.assertGreater(labelled["s_r02"]["position"][0]-labelled["s_r01"]["position"][0],1.9)
            self.assertEqual(frozen["instances"]["s"],row)

    def test_pose_jitter_and_repeated_disconnected_surfaces_fail_closed(self):
        row=contaminated()
        for i,o in enumerate(row["attributes"]):
            o["values"]["camera_xyz"]=[.124+.002*(i%2),1.,.124+.002*((i//2)%2)]
        self.assertEqual(pose_count(o["values"]["camera_xyz"] and tuple(o["values"]["camera_xyz"])
                                    for o in row["attributes"]),1)
        with self.assertRaisesRegex(ValueError,"independent camera"):
            prepare(row)
        row=contaminated()
        base=np.array([[x*.025+.0125,.35,z*.025+.0125] for x in range(12) for z in range(12)])
        for i,o in enumerate(row["attributes"]):
            pts=np.vstack((base,base+[0,.6,0],base+[2,0,0] if i==0 else np.empty((0,3))))
            o["values"][GRAPH_FIELD]=encode_surface(pts,GRAPH_VOXEL_M)
        failures={}
        with self.assertRaisesRegex(ValueError,"no independently supported clean surface"):
            prepare_candidates(row,failures)
        self.assertTrue(any("multiple substantial separated" in r for r in failures.values()))

    def test_existing_carrier_is_never_replaced_by_larger_recovery(self):
        from cognitive_vln.reasoning.cross_category_review import geometry_identity_merges
        old,new=make_row(),make_row()
        for name,row,n in [("old",old,10),("new",new,20)]:
            cells=encode_surface(np.array([[x*.025+.0125,.5125,z*.025+.0125] for x in range(n) for z in range(10)]),GRAPH_VOXEL_M)
            for i,o in enumerate(row["attributes"]):
                o["values"][GRAPH_FIELD]=cells
                o["frame"]=f"{name}{i}:front"
            row["views"]=[o["frame"] for o in row["attributes"]]
        rows={"old":old,"new":new}
        proposals={k:{"proposed_category":"chair"} for k in rows}
        frozen={"instances":rows,"evidence":{k:{"views":rows[k]["views"],"view_images":{}} for k in rows}}
        pairs=find_conflicts(frozen,proposals,rows,post_label=True)
        verdict={"status":"confirmed","category":"chair","issues":[],"suspect_refs":[]}
        for distinct in (set(),{frozenset(("old","new"))}):
            result={k:deepcopy(verdict) for k in rows}
            m,h=protect_existing_from_recovery(rows,result,pairs,{"new"},distinct)
            self.assertEqual(result["old"],verdict)
            self.assertNotEqual(result["new"]["status"],"confirmed")
            if distinct:
                self.assertIn("new",h)
                self.assertFalse(m)
            else:
                self.assertEqual(result["new"]["duplicate_of"],"old")
                self.assertEqual(repaired_rows(frozen,{"identity_merges":m})["old"],old)
        self.assertEqual(covered_recovery("new",old,{"old":(old,"chair")},{"chair"},set()),["old"])
        self.assertFalse(covered_recovery("new",new,{"old":(old,"chair")},{"chair"},set()))
        self.assertFalse(covered_recovery("new",old,{"old":(old,"chair")},{"table"},set()))
        self.assertFalse(covered_recovery("new",old,{"old":(old,"chair")},{"chair"},{frozenset(("old","new"))}))

    def test_recovery_batch_uses_one_request_and_offsets_every_image(self):
        class Teacher:
            calls=0
            def json_request(self,prompt,payload,images):
                self.calls+=1
                assert images==["a","plot_a","b","plot_b"]
                a,b=(payload["entities"][k] for k in ("a","b"))
                assert (a["image_layout"][0]["image"],a["retained_surface_image"])==(1,2)
                assert (b["image_layout"][0]["image"],b["retained_surface_image"])==(3,4)
                return {"objects":{k:{"status":"confirmed","category":"chair",
                    "object_type":"independent_object","alternative_categories":[],"evidence_refs":["f1","f2"],
                    "visual_cues":{"f1":"visible seat","f2":"visible back"},"issues":[],"remove_refs":{}}
                    for k in ("a","b")}}
            def accept_review(self,*a):pass
            def reject_review(self,*a):pass
        info={"allowed_refs":["f1","f2"],"image_layout":[{"image":1}],"retained_surface_image":2}
        batch={k:({"test":k},deepcopy(info),[k,"plot_"+k],{"f1":(0,0,0),"f2":(.3,0,0)}) for k in ("a","b")}
        rec={k:{} for k in batch};repairs={};external={};teacher=Teacher()
        review_mixed_batch(batch,teacher,rec,repairs,external)
        self.assertEqual(teacher.calls,1)
        self.assertEqual(set(repairs),{"a","b"})

    def test_depth_projection_rejects_changed_source_and_wrong_depth(self):
        with TemporaryDirectory() as td:
            root=Path(td); photo=root/"img.jpg"; Image.new("RGB",(128,128),"white").save(photo)
            row=contaminated()
            plan,_=prepare(row)
            r=plan["retained_surfaces"][1]
            cameras,depth_for=rgbd_catalog(row,root)
            src={"camera":cameras[r["ref"]],"rgb":file_record(photo),"depth":file_record(root/"depth.npy")}
            cfg={"context_resolution":128,"crop_resolution":128}
            result=projected_evidence(row,r,src,root,"test",cfg)
            self.assertGreaterEqual(result["visible_pixels"],12)
            np.save(root/"depth.npy",np.ones((128,128),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,"source changed"):
                projected_evidence(row,r,src,root,"test",cfg)
            src["depth"]=file_record(root/"depth.npy")
            with self.assertRaisesRegex(ValueError,"depth-consistent"):
                projected_evidence(row,r,src,root,"test",cfg)

    def test_group_review_cannot_revive_or_recontaminate_recovered_objects(self):
        from unittest.mock import patch
        from cognitive_vln.reasoning.experimental_group_review import review_groups
        from cognitive_vln.reasoning.observation_repair import observation_key
        row=contaminated()
        plan,clean=prepare(row)
        pending=deepcopy(row)
        for i,o in enumerate(pending["attributes"]):
            o["frame"]=f"pending{i}:front"
        pending["views"]=[o["frame"] for o in pending["attributes"]]
        old=make_row()
        for i,o in enumerate(old["attributes"]):
            o["frame"]=f"old{i}:front"
        old["views"]=[o["frame"] for o in old["attributes"]]
        frozen={"instances":{"old":old,"recovered":row,"pending":pending}}
        verdict={"status":"confirmed","category":"sofa","issues":[],"suspect_refs":[],
                 "review_stage":"gpt","requires_external_review":False,"evidence_refs":clean["views"]}
        audit={"model":"test","objects":{"old":deepcopy(verdict),"recovered":deepcopy(verdict),
                "pending":{**verdict,"status":"uncertain","category":None,"requires_external_review":True}},
                "gpt_verdicts":{"pending":deepcopy(verdict)},
                "observation_repairs":{"recovered":plan},
                "mixed_instance_recovery":{"recovered":{},"pending":{}}}
        raw={f"{eid}_{i}":{**r,"attributes":[o]} for eid,r in frozen["instances"].items()
             for i,o in enumerate(r["attributes"])}
        def gate(rows,raw_rows):
            self.assertEqual(set(rows),{"old"})
            self.assertEqual({observation_key(o) for r in raw_rows.values() for o in r["attributes"]},
                             {observation_key(o) for o in old["attributes"]})
            return lambda a,b:None
        def group(data,*args,**kwargs):
            self.assertEqual(set(data["semantic"]["entities"]),{"old"})
            return {}
        with TemporaryDirectory() as td, patch("cognitive_vln.reasoning.experimental_group_review.pair_gate_factory",gate), \
                patch("cognitive_vln.reasoning.experimental_group_review.run_large_instance_review",group):
            rows,verdicts,report=review_groups(frozen,raw,audit,Path(td),{"instance_labeling":{}},
                                            Path(td),{},"test")
        self.assertEqual(set(rows),{"old","recovered"})
        self.assertEqual(rows["recovered"]["position"],clean["position"])
        self.assertEqual(verdicts["pending"]["status"],"uncertain")
        self.assertEqual(report["mixed_recovery_excluded_ids"],["pending","recovered"])
