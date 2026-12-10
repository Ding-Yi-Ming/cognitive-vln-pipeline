"""Every potentially high, risky SAM landmark gets a bounded-by-count review."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from cognitive_vln.reasoning import targeted_object_review as review
from cognitive_vln.reasoning.evidence_trust import object_trust
from cognitive_vln.mapping.landmark_tiers import gpt_visual_confirmation
from cognitive_vln.mapping.semantic import decision_graph
from test_high_graph_base_anchors import fixture, obj as graph_obj


def row(label, *, tier="reliable", status="multi_view_detection", **extra):
    return {"category":label,"source":"sam31_depth","position":[1,1,1],
            "status":status,"confidence":.95,"evidence_refs":["f:front"],
            "targets":[{"node":"n"}],"detector_evidence":{"tier":tier},
            "detections":[{"frame":"f:front","values":{"category":label,
                "confidence":.95,"depth_supported_pixels":20,"mask_pixels":25,
                "polygon":[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]}}], **extra}


class MandatoryCoreTests(unittest.TestCase):
    def test_complete_queue_and_one_retry_preserves_ordinary_quota(self):
        entities={f"required{i}":row("curtain") for i in range(9)}
        entities["required8"]["requires_instance_review"]=True
        entities["known"]=row("sofa",status="confirmed",review_evidence=["f:front"])
        entities["group"]=row("mirror",status="confirmed",gpt_instance_review="merged",
                              instance_review_evidence={"group":["f:front"]})
        entities["safe"]=row("picture")
        entities.update({f"ordinary{i}":row("stool",tier="candidate",
                         status="unconfirmed_detection") for i in range(3)})
        data={"source":{"scene":"test"},"semantic":{"entities":entities,"regions":{}}}
        required_calls=[];ordinary_calls=[]
        class Teacher:
            def __init__(self,mode,config,root):
                self.required=Path(root).name=="mandatory_core"
                self.calls=0;self.cache_hits=0
                self.limit=config["max_calls_total"]
            def json_request(self,prompt,context,images):
                self.calls+=1
                assert self.calls<=self.limit
                ids=set(context["entities"])
                (required_calls if self.required else ordinary_calls).append(ids)
                if self.required and self.calls==1:
                    ids.remove("required0")  # missing verdict must retry
                return {"entity_updates":{k:{"status":"rejected" if k=="required1" else
                    "uncertain" if k=="required2" else "confirmed","evidence_refs":["f:front"]} for k in ids}}
            def accept_review(self,*args):pass
            def reject_review(self,*args):pass
        with TemporaryDirectory() as tmp, patch.object(review,"MappingTeacher",Teacher):
            root=Path(tmp);im=root/"real.jpg";Image.new("RGB",(128,128),"gray").save(im)
            audit=review.run_targeted_review(data,tmp,
                {"review":{"max_output_tokens":1000},"targeted_object_review":{"max_calls":1,"batch_size":2}},
                root/"review","sam31",image_paths={"f:front":im})
        m=audit["mandatory_core_review"]
        self.assertEqual(m["required_count"],9)
        self.assertEqual(m["already_verified_count"],2)
        self.assertEqual(m["reviewed_count"],9)
        self.assertEqual(m["unreviewed_count"],0)
        self.assertEqual(m["counts"],{"confirmed":7,"rejected":1,"uncertain":1})
        self.assertEqual(m["status"],"completed")
        self.assertEqual(len(required_calls),6) # five full-pass batches + one retry
        self.assertEqual(len(ordinary_calls),1)
        self.assertEqual(len(ordinary_calls[0]),2)
        self.assertNotIn("required1",entities)
        self.assertEqual(object_trust(entities["required2"]),"possible")
        self.assertEqual(object_trust(entities["required8"]),"possible") # identity gate remains
        self.assertTrue(gpt_visual_confirmation(entities["required0"]))
        self.assertEqual(object_trust(entities["safe"]),"reliable")

    def test_missing_images_audited_and_no_high_promotion(self):
        e={"x":row("bed"),"old":row("desk",status="confirmed")}
        data={"source":{"scene":"test"},"semantic":{"entities":e,"regions":{}}}
        with TemporaryDirectory() as tmp, patch.object(review,"MappingTeacher") as teacher:
            audit=review.run_targeted_review(data,tmp,{"review":{"max_output_tokens":1000}},
                    Path(tmp)/"review","sam31")
            teacher.return_value.json_request.assert_not_called()
        self.assertEqual(set(audit["mandatory_core_review"]["missing_image_ids"]),set(e))
        self.assertEqual(audit["mandatory_core_review"]["reviewed_count"],0)
        self.assertTrue(all(object_trust(r)=="possible" for r in e.values()))

    def test_graph_gate_even_disabled_review_and_only_sam(self):
        nodes,edges,regions=fixture()
        opts=dict(region_anchors=regions,core_landmarks=True,events_builder=lambda *_:[])
        bare=decision_graph(deepcopy(nodes),edges,{},**opts)
        target=sorted(set(nodes)-set(bare["base_nodes"]))[0]
        risky=graph_obj("sofa",target,nodes)
        risky.update(source="sam31_depth",status="multi_view_detection",
                     detector_evidence={"tier":"reliable"},evidence_refs=["f:front"])
        def check(row, sam=False):
            r=deepcopy(row)
            return decision_graph(deepcopy(nodes),edges,{"entity":r},
                                    sam31_landmarks=sam,**opts)["object_nodes"]
        self.assertEqual(check(risky),[])
        self.assertEqual(check({**risky,"status":"confirmed"}),[])
        self.assertEqual(check({**risky,"status":"confirmed","review_evidence":["invented:front"]}),[])
        self.assertEqual(check({**risky,"status":"confirmed","review_evidence":["f:front"]}),[target])
        self.assertEqual(check({**risky,"category":"picture"}),[target])
        self.assertEqual(check({**risky,"source":"yoloe_depth"}),[target])
        self.assertEqual(check({**risky,"source":""},sam=True),[])

    def test_mandatory_missing_top_views_backfills_archived_view(self):
        e=row("desk")
        e["detections"]=[{"frame":f"{i}:front","values":{**e["detections"][0]["values"],
                        "confidence":.9-i*.1}} for i in range(3)]
        e["evidence_refs"]=[o["frame"] for o in e["detections"]]
        with TemporaryDirectory() as tmp:
            root=Path(tmp);im=root/"actual.jpg";Image.new("RGB",(128,128),"gray").save(im)
            def image_for(ref):
                return im if ref=="2:front" else root/"missing.jpg"
            rows,files=review.render_batch(["desk"],{"desk":e},image_for,root,1,2,
                                           backfill_missing_views=True)
            self.assertEqual(rows["desk"]["views"],["2:front"])
            self.assertEqual(len(files),1)
            original,_=review.render_batch(["desk"],{"desk":e},image_for,root,2,2)
            self.assertEqual(original,{})

    def test_offline_spatial_priority_unchanged_by_new_semantic_gate(self):
        from cognitive_vln.reasoning.mapping_review_priority import review_priority
        risky=row("lamp")
        original={**risky,"source":"yoloe_depth"}
        self.assertEqual(object_trust(risky),"possible")
        self.assertEqual(object_trust(original),"reliable")
        self.assertEqual(review_priority(risky),review_priority(original))
