import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cognitive_vln.io import digest, file_digest, read_json, write_json
from cognitive_vln.reasoning.object_far_audit import measure, stratified_sample, summarize, run, visible_recall


class FarAuditTests(unittest.TestCase):
    def setUp(self):
        self.cam={"width":32,"height":32,"fx":16,"fy":16,"cx":15.5,"cy":15.5}
        self.poly=[[.40,.40],[.60,.40],[.60,.60],[.40,.60]]

    def test_full_far_depth_and_invalid_depth(self):
        d=np.full((32,32),4.)
        r=measure(self.poly,d,self.cam,(648,648),10.)
        self.assertEqual(r["range_bin"],"3-5m")
        self.assertGreater(r["range_median_m"],4.)
        self.assertEqual(r["fraction_beyond_3m"],1.)
        self.assertEqual(r["size_bin"],"64px-plus")
        r=measure(self.poly,d*float("nan"),self.cam,(648,648),10.)
        self.assertIsNone(r["range_median_m"])
        self.assertEqual(r["range_bin"],"unknown")
        self.assertEqual(r["valid_depth_pixels"],0)
        with self.assertRaises(ValueError):
            measure(self.poly,d,self.cam,(648,324),10.)

    def test_off_axis_measured_range_not_optical_depth(self):
        poly=[[.85,.85],[.99,.85],[.99,.99],[.85,.99]]
        r=measure(poly,np.full((32,32),2.8),self.cam,(648,648),10.)
        self.assertGreater(r["range_median_m"],3.)
        self.assertEqual(r["range_bin"],"3-5m")

    def test_unknowns_not_counted_and_admission_errors_separate(self):
        rows={k:{"range_bin":"3-5m","size_bin":"under-24px"} for k in "abcde"}
        sample=stratified_sample(rows,3,9)
        self.assertEqual(sample,stratified_sample(dict(reversed(list(rows.items()))),3,9))
        review={"a":{"region":"valid_partial","category":"correct"},
                "b":{"region":"mixed_or_wrong","category":"incorrect"},
                "c":{"region":"unclear","category":"unclear"}}
        s=summarize(rows,list(rows),review,{"baseline":{"b"},"quality":{"a","b","d"}})
        v=s["3-5m / under-24px"]
        self.assertEqual(v["label_correct_fraction_assessed"],.5)
        self.assertEqual(v["usable_region_fraction_assessed"],.5)
        self.assertEqual(v["region_counts"]["unreviewed"],2)
        self.assertEqual(v["admissions"]["baseline"]["sample_usable_regions_rejected"],1)
        self.assertEqual(v["admissions"]["quality"]["sample_wrong_regions_admitted"],1)
        with self.assertRaises(ValueError):
            summarize(rows,["a"],review,{})

    def test_visible_recall_distinguishes_discovery_and_sam_misses(self):
        shared={"rows":{"f":{},"g":{},"h":{}},"inventory":{"f":["sofa"],"g":[],"h":["sofa"]}}
        rows={"m":{"ref":"f"},"n":{"ref":"h"}}
        truth={"objects":{"a":{"category":"sofa"},"b":{"category":"chair"}},
               "view_objects":{"f":["a","b"],"g":["a"],"h":["a"]},
               "masks":{"m":None},"view_object_range_m":{"f":{"a":4.,"b":4.},"g":{"a":6.}}}
        report=visible_recall(shared,rows,truth)
        self.assertEqual(report["incomplete_truth_views_skipped"],1)
        self.assertEqual(report["bins"]["3-5m"]["sam_miss_after_discovery"],1)
        self.assertEqual(report["bins"]["3-5m"]["no_category_discovered"],1)
        self.assertEqual(report["bins"]["over-5m"]["sam_object_recall"],0.)

    def test_frozen_replay_and_input_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); cap=p/"capture"; cap.mkdir();out=p/"out";out.mkdir()
            dep=cap/"depth.npy";np.save(dep,np.full((32,32),4.))
            rgb=cap/"im.jpg";Image.new("RGB",(96,96),"white").save(rgb)
            write_json(cap/"frames.json",[{"id":"f","views":{"front":{"depth":"depth.npy","camera":self.cam}}}])
            write_json(cap/"config.json",{"sensors":{"depth_max_m":10.}})
            manifest={"capture_frames_sha256":file_digest(cap/"frames.json"),"refs":["f:front"],
                      "inputs":{"f:front":{"camera":self.cam,"depth_sha256":file_digest(dep)}}}
            write_json(out/"manifest.json",manifest)
            mid="mtest";write_json(out/"shared/inference.json",{"identity_sha256":digest(manifest),
              "images":{"f:front":str(rgb)},"image_sha256":{"f:front":file_digest(rgb)},
              "rows":{"f:front":{"response":{"detections":[{"experiment_mask_id":mid,"polygon":self.poly,
              "confidence":.92,"proposal_hint":"sofa"}]}}}})
            run(cap,out,12,1)
            a=out/"far-audit"
            self.assertTrue((a/"panels/mtest.jpg").is_file())
            self.assertEqual(read_json(a/"summary.json")["reviewed"],0)
            self.assertEqual(read_json(a/"measurements.json")[mid]["range_bin"],"3-5m")
            review=a/"review.json";write_json(review,{mid:{"region":"valid_partial","category":"correct"}})
            write_json(out/"quality/raw-instances.json",{"s":{"attributes":[{"values":{"experiment_mask_id":mid}}]}})
            run(cap,out,12,1,review)
            self.assertEqual(read_json(a/"summary.json")["reviewed"],1)
            with self.assertRaises(ValueError): run(cap,out,12,2)
            np.save(dep,np.full((32,32),2.))
            with self.assertRaises(ValueError): run(cap,out,12,1)


if __name__=="__main__":
    unittest.main()
