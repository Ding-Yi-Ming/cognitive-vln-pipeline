import json
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cognitive_vln.habitat import camera_points
from cognitive_vln.v3.boxer_boxes import (WORLD, box2d, camera_pose, intrinsics,
    depth_image, map_proposals, inference_proposals, make_jobs, stream_jobs, read_stream_row,
    main, boxer_filter_settings)


def camera():
    return {"position":[1.2, 1.3, -2.5],
            "rotation_xyzw":Rotation.from_euler("xyz", [12, 37, -5], degrees=True).as_quat().tolist(),
            "width":256,"height":256,"fx":128.,"fy":128.,"cx":127.5,"cy":127.5}


def polygon():
    return [[.25,.2],[.75,.2],[.75,.8],[.25,.8]]


def example():
    cam=camera()
    frame={"id":"f0","episode_id":1,"views":{"front":{"camera":cam,"rgb":"rgb.jpg","depth":"depth.npz"}}}
    obs={"frame":"f0:front","values":{"polygon":polygon(),"confidence":.9,"proposal_hint":"chair","category":"sofa"}}
    data={"source":{"scene":"test"},"frames":{"f0":frame},"semantic":{"entities":{
        "old":{"source":"sam31_object_replay_rgbd","category":"sofa","detections":[obs]}}}}
    return data,frame


class BoxerAdapterTests(unittest.TestCase):
    def test_standalone_uses_production_filter_defaults(self):
        with patch("cognitive_vln.v3.boxer_boxes.run") as run:
            main(["--map","map.json","--capture","capture","--sam-inference","historical.json",
                  "--boxer-root","../boxer","--output","out"])
        args = run.call_args.args[0]
        self.assertEqual((args.thresh3d,args.fusion_conf,args.fusion_iou,args.min_detections),
                         (.25,.40,.30,1))
        self.assertEqual(boxer_filter_settings(), {k:getattr(args,k) for k in boxer_filter_settings()})

    def test_standalone_accepts_explicit_historical_thresholds(self):
        with patch("cognitive_vln.v3.boxer_boxes.run") as run:
            main(["--map","map.json","--capture","capture","--boxer-root","../boxer","--output","out",
                  "--thresh3d",".50","--fusion-conf",".55","--fusion-iou",".30","--min-detections","4"])
        args = run.call_args.args[0]
        self.assertEqual((args.thresh3d,args.fusion_conf,args.fusion_iou,args.min_detections),
                         (.50,.55,.30,4))

    def test_custom_config_and_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"config.json"
            path.write_text(json.dumps({"mapping":{"boxer":{"thresh3d":.31,"min_detections":2}}}))
            result = boxer_filter_settings({"min_detections":1},config_path=path)
            self.assertEqual(result["thresh3d"],.31)
            self.assertEqual(result["min_detections"],1)
            self.assertEqual(result["fusion_conf"],.40)
            with self.assertRaises(ValueError):
                boxer_filter_settings({"min_detections":0},config_path=path)

    def test_optical_pose_matches_original_habitat_projection(self):
        cam=camera()
        r,t=camera_pose(cam)
        u,v,d=np.array([5.,130.,230.]),np.array([21.,127.5,220.]),np.array([2.,.7,4.])
        xyz=np.column_stack(((u-cam["cx"])*d/cam["fx"],(v-cam["cy"])*d/cam["fy"],d))
        expected=camera_points(u,v,d,cam) @ WORLD.T
        np.testing.assert_allclose(xyz @ r.T+t,expected,atol=1e-6)
        np.testing.assert_allclose(r.T @ r,np.eye(3),atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(r),1.,places=6)

    def test_resize_and_box_format(self):
        self.assertEqual(intrinsics(camera(),960,960),(480.,480.,479.5,479.5))
        self.assertEqual(box2d(polygon(),960,960),[239.5,719.5,191.5,767.5])
        with self.assertRaises(ValueError):
            box2d([[0,.1],[0,.2],[0,.3]],960,960)

    def test_no_prior_semantic_label_leak(self):
        data,_=example()
        p=map_proposals(data)["f0:front"][0]
        self.assertEqual(p["label"],"chair")
        self.assertEqual(p["prior_entity_id"],"old")

    def test_native_input_uses_original_rgbd_and_checks_split(self):
        data,frame=example()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"frames.json").write_text(json.dumps([frame]))
            (root/"split.json").write_text(json.dumps({"mapping":[{"id":1}]}))
            jobs,source=make_jobs(data,capture=root)
            self.assertEqual(source,"selected_map_observations_rgbd")
            self.assertEqual(jobs[0][1:3],(root/"rgb.jpg",root/"depth.npz"))
            (root/"split.json").write_text(json.dumps({"mapping":[{"id":2}]}))
            with self.assertRaises(ValueError):
                make_jobs(data,capture=root)

    def test_frozen_inference_uses_raw_proposals_and_exact_rgb_path(self):
        data,frame=example()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"frames.json").write_text(json.dumps([frame]))
            (root/"split.json").write_text(json.dumps({"mapping":[{"id":1}]}))
            source=root/"inference.json"
            source.write_text(json.dumps({"rows":{"f0:front":{"response":{"detections":[
                {"polygon":polygon(),"confidence":.8,"category":"table"}]}}},
                "images":{"f0:front":str(root/"actual-detector-rgb.jpg")}}))
            jobs,mode=make_jobs(data,capture=root,inference=source)
            self.assertEqual(mode,"raw_sam_rgbd")
            self.assertEqual(jobs[0][1],root/"actual-detector-rgb.jpg")
            self.assertEqual(jobs[0][-1][0]["label"],"table")

    def test_empty_inference_view_preserved_for_coverage(self):
        data,frame=example()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"frames.json").write_text(json.dumps([frame]))
            (root/"split.json").write_text(json.dumps({"mapping":[{"id":1}]}))
            source=root/"inference.json"
            source.write_text(json.dumps({"rows":{"f0:front":{"response":{"detections":[]}}},
                                          "images":{"f0:front":str(root/"rgb.jpg")}}))
            jobs,mode=make_jobs(data,capture=root,inference=source)
            self.assertEqual(mode,"raw_sam_rgbd")
            self.assertEqual(len(jobs),1)
            self.assertEqual(jobs[0][-1],[])

    def test_rgb_only_diagnostic_has_no_imputed_depth(self):
        data,_=example()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"manifest.json"
            p.write_text(json.dumps([{"ref":"f0:front","image":"evidence.jpg",
                "proposals":[{"polygon":polygon(),"label":"chair","score2d":.8}]}]))
            jobs,source=make_jobs(data,evidence=p)
            self.assertEqual(source,"archived_review_rgb_only")
            self.assertIsNone(jobs[0][2])

    def test_native_depth_units_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"depth.npz"
            np.savez(p,depth=np.array([[1.25,np.nan],[np.inf,-1]]))
            np.testing.assert_array_equal(depth_image(p),[[1.25,0],[0,0]])

    def test_stream_plan_validates_original_capture_and_waits_for_proposals(self):
        data,frame=example()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"frames.json").write_text(json.dumps([frame]))
            (root/"split.json").write_text(json.dumps({"mapping":[{"id":1}]}))
            plan=root/"plan.json"
            plan.write_text(json.dumps({"images":{"f0:front":str(root/"actual.jpg")},
                                       "prompt_classes":["table","chair"]}))
            jobs, labels=stream_jobs(data,root,plan)
            self.assertEqual(labels,["chair","table"])
            self.assertEqual(jobs[0][1:3],(root/"actual.jpg",root/"depth.npz"))
            self.assertIsNone(jobs[0][-1])
            (root/"split.json").write_text(json.dumps({"mapping":[]}))
            with self.assertRaises(ValueError):
                stream_jobs(data,root,plan)

    def test_stream_rows_preserve_empty_and_reject_bad_order_or_eof(self):
        row={"ref":"f0:front","proposals":[],"sam_ready_monotonic_s":1.25}
        stream=io.StringIO(json.dumps(row)+"\n")
        self.assertEqual(read_stream_row(stream,"f0:front",["chair"]),([],1.25))
        with self.assertRaises(EOFError):
            read_stream_row(stream,"f1:front",["chair"])
        with self.assertRaisesRegex(ValueError,"order mismatch"):
            read_stream_row(io.StringIO(json.dumps(row)),"f1:front",["chair"])
        row["proposals"]=[{"label":"unprompted"}]
        with self.assertRaisesRegex(ValueError,"invalid SAM stream"):
            read_stream_row(io.StringIO(json.dumps(row)),"f0:front",["chair"])


if __name__ == "__main__":
    unittest.main()
