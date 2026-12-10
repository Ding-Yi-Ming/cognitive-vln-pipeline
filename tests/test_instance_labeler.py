"""CPU-only regressions for the decoupled annotation interface."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.sam31_detector import UNLABELED, deduplicate
from cognitive_vln.mapping.object_vocabulary import sam31_mapping_detections
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.object_fusion import DEFAULT_POLICY
from cognitive_vln.reasoning.instance_labeler import (
    freeze_instances, load_frozen, annotate, apply_labels, validate_response, MODELS
)


class FakeWorker:
    def __init__(self, python, kind, model, log, timeout):
        self.meta = {"model":Path(model).name}
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def call(self, request):
        assert UNLABELED not in request["prompt"]
        refs=json.loads(request["prompt"].split("Requested instances and view refs: ")[1])
        objects={eid:{"status":"confirmed","category":"sofa" if self.meta["model"]==MODELS[0] else "chair",
                      "evidence_refs":views} for eid,views in refs.items()}
        return {"text":json.dumps({"objects":objects}), "input_tokens":123,"output_tokens":24,"seconds":.1}


def row(eid, category=UNLABELED):
    return {"category":category,"kind":"landmark","source":"sam31_rgbd","position":[0.,0.,0.],
            "views":[eid+":front"],"confidence":.9,
            "attributes":[{"frame":eid+":front","values":{"category":category,
                    "polygon":[[.1,.1],[.8,.1],[.8,.8],[.1,.8]],"depth_supported_pixels":25,
                    "mask_pixels":30,"center_xyz":[0.,0.,0.],"bounds_xyz":[[0.,0.,0.],[.1,.1,.1]],
                    "camera_xyz":[0.,0.,1.],"confidence":.9}}]}


class AnnotationTests(unittest.TestCase):
    def test_no_implicit_category_or_distance_merging(self):
        records={"a":row("a"),"b":row("b")}
        consolidate_mask_graph(records,DEFAULT_POLICY)
        self.assertEqual(set(records),{"a","b"})
        source={"class_agnostic":True,"detections":[{"category":UNLABELED}],
                "max_detections_excluded":[{"category":UNLABELED}]}
        out,excluded=sam31_mapping_detections(source,[])
        self.assertEqual(len(out["detections"]),2)
        self.assertEqual(excluded,[])
        source["detections"][0]["category"]="sofa"
        with self.assertRaises(ValueError): sam31_mapping_detections(source,[])

    def test_nested_masks_preserved(self):
        a=np.ones((10,10),dtype=bool)
        b=np.zeros((10,10),dtype=bool);b[:4,:4]=True
        kept,_,_=deduplicate([({"category":UNLABELED,"confidence":.9},a),
                               ({"category":UNLABELED,"confidence":.8},b)])
        self.assertEqual(len(kept),2)

    def test_shared_frozen_evidence_and_model_isolation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            rgb=root/"rgb.jpg";Image.new("RGB",(100,100),"white").save(rgb)
            entities={"a":row("a"),"b":row("b")}
            def image_for(ref):
                if ref.startswith("b"):raise KeyError(ref)
                return rgb
            frozen_path=freeze_instances(entities,image_for,root,{},identity={"scene":"test"},metadata={})
            frozen=load_frozen(frozen_path,identity={"scene":"test"})
            first=annotate(frozen_path,root/"27",{"instance_labeling":{"strategy":"single_pass"}},worker_factory=FakeWorker)
            second=annotate(frozen_path,root/"9",{"instance_labeling":{"model":MODELS[1],"strategy":"single_pass"}},worker_factory=FakeWorker)
            self.assertEqual(first["input_sha256"],second["input_sha256"])
            self.assertEqual(first["missing_images"],["b"])
            a,b=apply_labels(frozen,first),apply_labels(frozen,second)
            self.assertEqual(a["a"]["category"],"sofa")
            self.assertEqual(b["a"]["category"],"chair")
            self.assertEqual(a["a"]["position"],b["a"]["position"])
            self.assertEqual(frozen["instances"]["a"]["category"],UNLABELED)
            self.assertEqual(a["a"]["attributes"][0]["values"]["raw_category"],UNLABELED)
            self.assertEqual(first["input_tokens"],123)
            again=annotate(frozen_path,root/"27",{"instance_labeling":{"strategy":"single_pass"}},worker_factory=FakeWorker)
            self.assertEqual(again["cache_hits"],1)
            self.assertEqual(again["input_tokens"],0)
            (root/frozen["evidence"]["a"]["image"]).write_bytes(b"tampered")
            with self.assertRaises(ValueError):load_frozen(frozen_path)

    def test_evidence_and_schema_validation(self):
        expected={"a":["a:front"],"b":["b:front"]}
        valid,errors=validate_response({"objects":{
            "a":{"status":"confirmed","category":"sofa","evidence_refs":["a:front"]},
            "b":{"status":"confirmed","category":"chair","evidence_refs":["wrong:front"]},
            "fake":{"status":"confirmed","category":"bed","evidence_refs":["a:front"]}
        }},expected)
        self.assertEqual(set(valid),{"a"})
        self.assertEqual(set(errors),{"b"})

if __name__=="__main__":unittest.main()
