"""CPU-only regression: overlap, order, failures, and identical geometry/evidence."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cognitive_vln.io import read_json
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.view_pipeline import OrderedViewPipeline, admit_view
from cognitive_vln.semantic.instance_labeler import freeze_instances
from test_object_experiment import camera, mask, world


class ViewPipelineTests(unittest.TestCase):
    def test_cpu_worker_overlaps_producer_and_commits_in_order(self):
        begun, release = threading.Event(), threading.Event()
        events = []
        caller = threading.get_ident()

        def work():
            self.assertNotEqual(threading.get_ident(), caller)
            begun.set()
            if not release.wait(3):
                raise AssertionError("producer stalled behind CPU admission")
            return "first"

        def commit(ref, result):
            self.assertEqual(threading.get_ident(), caller)
            events.append((ref, result))

        with OrderedViewPipeline(commit) as pipeline:
            pipeline.submit("a", work)
            self.assertTrue(begun.wait(3))
            self.assertEqual(events, [])
            # The next SAM result may arrive while admission is still pending.
            with self.assertRaisesRegex(RuntimeError, "drain"):
                pipeline.submit("b", lambda: "second")
            release.set()
            pipeline.drain()
            pipeline.submit("b", lambda: "second")
            pipeline.drain()
            report = pipeline.report()
        self.assertEqual(events, [("a", "first"), ("b", "second")])
        self.assertEqual(report["completed"], 2)
        self.assertEqual(report["max_pending_views"], 1)
        self.assertEqual(report["failed"], 0)

    def test_errors_are_ordered_and_unhandled_errors_propagate(self):
        events = []
        def fail():
            raise ValueError("bad depth")
        with OrderedViewPipeline(lambda ref,result: events.append((ref,result)),
                                 on_error=lambda ref,error: events.append((ref,str(error)))) as pipeline:
            pipeline.submit("a", fail)
            pipeline.drain()
            pipeline.submit("b", lambda: "ok")
            pipeline.drain()
            self.assertEqual(pipeline.report()["failed"], 1)
        self.assertEqual(events, [("a","bad depth"), ("b","ok")])
        with self.assertRaisesRegex(ValueError, "bad depth"):
            with OrderedViewPipeline(lambda *_: None) as pipeline:
                pipeline.submit("a", fail)
                pipeline.drain()

    def test_serial_and_pipeline_have_identical_geometry(self):
        with tempfile.TemporaryDirectory() as root:
            image = Path(root)/"rgb.jpg"
            Image.new("RGB",(128,128),"white").save(image)
            rows = [
                (f"f{i}:front", {"detections":[mask(30-i*4,75-i*4,ident=f"m{i}"),
                                              mask(91-i*2,110-i*2,ident=f"n{i}",hint="chair")]},
                    np.full((128,128),2.),camera(x))
                for i,x in enumerate([0.,.125,.25,.375])
            ]
            runs=[]
            with patch("cognitive_vln.pipeline.world.timestamp",return_value="frozen-time"):
                for enabled in (False, True):
                    w=world()
                    admissions={}
                    with OrderedViewPipeline(lambda ref,result: admissions.update({ref:result[0]}),
                                             enabled=enabled) as pipeline:
                        for ref,response,depth,cam in rows:
                            pipeline.drain()
                            pipeline.submit(ref,lambda ref=ref,response=response,depth=depth,cam=cam:
                                            admit_view(w,response,ref,depth,cam,image))
                        pipeline.drain()
                    before = w.sam31_range_report()
                    audit = consolidate_mask_graph(w.entities,w.object_policy)
                    audit.pop("timings",None)
                    runs.append((admissions,before,w.entities,audit))
            self.assertEqual(runs[0][:3],runs[1][:3])
            # New performance fields are diagnostic, not semantic.
            self.assertEqual({k:v for k,v in runs[0][3].items() if "second" not in k},
                             {k:v for k,v in runs[1][3].items() if "second" not in k})

    def test_raw_mask_replay_is_idempotent(self):
        with tempfile.TemporaryDirectory() as root:
            image=Path(root)/"rgb.jpg"
            Image.new("RGB",(128,128),"white").save(image)
            w=world()
            row={**mask(30,75,ident="m"),"raw_mask_id":"stable-mask"}
            args=(w,{"detections":[row]},"f0:front",np.full((128,128),2.),camera(0.),image)
            admit_view(*args)
            count=len(w.entities)
            assert count>0
            admit_view(*args)
            self.assertEqual(len(w.entities),count)

    def test_parallel_evidence_matches_serial_bytes(self):
        from test_instance_labeler import row
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            image=root/"source.jpg"
            Image.new("RGB",(128,128),"gold").save(image)
            entities={eid:row(eid) for eid in ("b","a","c","d")}
            serial=root/"serial";parallel=root/"parallel"
            for workers,dest in ((1,serial),(4,parallel)):
                freeze_instances(entities,lambda _:image,dest,
                    {"mapping":{"semantic_evidence_workers":workers},
                     "instance_labeling":{"strategy":"landmark"}},
                    identity={"scene":"test"},metadata={})
            self.assertEqual(read_json(serial/"frozen_instances.json"),
                             read_json(parallel/"frozen_instances.json"))
            a={p.name:p.read_bytes() for p in (serial/"instance_label_evidence").iterdir()}
            b={p.name:p.read_bytes() for p in (parallel/"instance_label_evidence").iterdir()}
            self.assertGreater(len(a),4)
            self.assertEqual(a,b)
            self.assertEqual(read_json(parallel/"instance-evidence-pipeline.json")["workers"],4)


if __name__ == "__main__":
    unittest.main()
