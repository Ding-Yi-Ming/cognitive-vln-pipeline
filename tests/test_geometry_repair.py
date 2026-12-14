"""GPT can retract an erroneous wall with provenance, never grant imaginary free cells."""
import tempfile
import unittest
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy.ndimage import label
from cognitive_vln.io import digest,read_json
from cognitive_vln.mapping.geometry import Fusion
from cognitive_vln.mapping import geometry_repair as repair
from cognitive_vln.mapping.teacher_mapping import validate_action
from cognitive_vln.mapping.fusion_checkpoint import payload,restore_payload
from cognitive_vln.mapping.loop_guard import MappingLoopGuard


def ground():
    fusion=Fusion()
    row=fusion.floor(0.)
    for x in range(30):
        for z in range(16):
            row["floor"][(x,z)]=3
            row["ray"][(x,z)]=6
            row["ground_heights"][(x,z)]=[0.]
    fusion.visit([.55,0,.75])
    return fusion,row


def glass(fusion,cells,ref="f00000:front"):
    for cell in cells:
        fusion.hazards.votes[0]["glass"][cell][ref]=(.55,1.25,.75)
    fusion.hazards.observations[(ref,"glass",())]={"category":"glass","floor_id":0,
        "evidence_ref":ref,"polygon":[[.2,.2],[.5,.2],[.5,.6],[.2,.6]]}
    fusion.invalidate(0)


def candidate(cells,kind,ref="f00000:front"):
    cells=sorted(cells)
    return {"id":"R"+digest([0,kind,cells,[ref]])[:9],
        "kind":kind,"floor_id":0,"cells":[list(c) for c in cells],"evidence_refs":[ref]}


def action(row):
    return {"target_id":row["id"],"evidence_refs":row["evidence_refs"],
            "reason":"Real floor continues through the wrongly projected obstacle."}


class RepairTests(unittest.TestCase):
    def test_false_glass_reopens_two_components_preserving_raw_votes(self):
        f,row=ground()
        cells=[(14,z) for z in range(16)]
        glass(f,cells)
        before=f.finalize()[0]
        self.assertEqual(label(before.nav)[1],2)
        obj=candidate(cells,"false_glass_projection")
        audit=repair.apply(f,obj,action(obj),frame="f00000",decision=1)
        after=f.finalize()[0]
        self.assertEqual(audit["status"],"applied")
        self.assertGreater(audit["nav_gain_cells"],0)
        self.assertEqual(label(after.nav)[1],1)
        self.assertEqual(len(f.hazards.votes[0]["glass"]),16)
        self.assertEqual(f.hazards.keys(0),set())
        self.assertEqual(len(audit["applied_cells"]),16)
        # Resume from actual source evidence or keep a validated checkpoint.
        fresh,_=ground();glass(fresh,cells)
        repair.replay_decision(fresh,{"frame":"f00000","choice":{"geometry_repair":action(obj)},
            "geometry_repair_audit":audit},{"f00000":{"views":{"front":{}}}})
        self.assertTrue(np.array_equal(fresh.finalize()[0].nav,after.nav))
        restored=restore_payload(read_json("configs/main.json"),payload(f))
        self.assertEqual(restored.repair_history,[audit])
        self.assertEqual(restored.hazards.keys(0),set())
        # A NEW independent glass observation is not suppressed by a past edit.
        glass(f,cells,"f00001:front")
        self.assertEqual(label(f.finalize()[0].nav)[1],2)

    def test_semantic_correction_cannot_delete_lidar_collision_drop_or_water(self):
        f,row=ground()
        cells=[(10,5),(10,6),(10,7),(10,8)]
        glass(f,cells)
        row["lidar_hit"][cells[0]]=2;row["hit"][cells[0]]=2
        row["collision"].add(cells[1])
        row["floor"].pop(cells[2]);row["drop"][cells[2]]=2
        f.hazards.votes[0]["water"][cells[3]]["f00002:front"]=(0,1,0)
        obj=candidate(cells,"false_glass_projection")
        repair.apply(f,obj,action(obj),frame="f00000",decision=1)
        layer=f.finalize()[0]
        self.assertTrue(all(layer.blocked[tuple(np.asarray(c)-layer.origin)] for c in cells))

    def test_rgbd_wall_override_keeps_raw_data_and_later_hits_restore_wall(self):
        f,row=ground();cells=[(14,z) for z in range(16)]
        for c in cells: row["hit"][c]=2
        self.assertEqual(label(f.finalize()[0].nav)[1],2)
        obj=candidate(cells,"contradicted_rgbd_wall")
        audit=repair.apply(f,obj,action(obj),frame="f00000",decision=1)
        self.assertEqual(audit["status"],"applied")
        self.assertEqual(label(f.finalize()[0].nav)[1],1)
        self.assertEqual(row["hit"][(14,5)],2)
        for c in cells: row["hit"][c]+=1
        f.invalidate(0)
        self.assertEqual(label(f.finalize()[0].nav)[1],2)

    def test_catalog_provides_actual_glass_source_and_review_image(self):
        f,_=ground();cells=[(14,z) for z in range(16)];glass(f,cells)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);Image.new("RGB",(80,80)).save(root/"front.jpg")
            frames={"f00000":{"views":{"front":{"rgb":"front.jpg"}}}}
            rows=repair.catalog(f,f.finalize(),frames,"f00000",None,[.55,0,.75],root,lambda _:None)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["cells"],[list(c) for c in cells])
            self.assertEqual(rows[0]["evidence_refs"],["f00000:front"])
            image=repair.review_image(rows,frames,root,root/"review.jpg")
            self.assertTrue(image.is_file())

    def test_validate_gpt_action_and_loop_reset_only_for_real_gain(self):
        obj=candidate([(14,5)],"false_glass_projection")
        req={"phase":"TASK","views":["front"],"geometry_repair_candidates":[obj]}
        valid={"geometry_repair":action(obj)}
        self.assertEqual(validate_action(valid,req),valid)
        for bad in ({**valid,"steps":1},{"geometry_repair":{**action(obj),"evidence_refs":["fake:front"]}},
                    {"geometry_repair":{**action(obj),"target_id":"fake"}}):
            with self.assertRaises(ValueError): validate_action(bad,req)
        guard=MappingLoopGuard();guard.recovering=True
        guard.acknowledge_repair([0,0,0],0)
        self.assertTrue(guard.recovering)
        guard.acknowledge_repair([0,0,0],1)
        self.assertFalse(guard.recovering)

    def test_collector_gpt_action_reopens_map_and_persists_audit(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import ANY, patch
        from cognitive_vln.mapping import manual
        from test_waypoint_navigation import Sim,points
        cfg=read_json("configs/main.json")
        cfg["mapping_tasks"]=1
        cfg["mapping"]["route_survey"]["enabled"]=False
        cfg["mapping"]["robot_clearance_m"]=.1
        sim=Sim([.55,0,2.55])
        sim.obs["mapping_clouds"]=[{"source":"ground_depth","origin":[.55,.6,2.55],
                                   "points":points(0,11,0,30)}]
        actual_save=manual.Recorder.save
        inserted=[]
        def save(rec,*args):
            fid=actual_save(rec,*args)
            if not inserted:
                glass(rec.fusion,[(x,15) for x in range(11)],fid+":front")
                rec.sync_grid();inserted.append(fid)
            return fid
        calls=[]
        class GPT:
            def __init__(self,*args): pass
            def json_request(self,system,request,images):
                calls.append(request)
                if len(calls)==1:
                    self.assert_candidate=request["geometry_repair_candidates"][0]
                    assert any("geometry-repair-evidence" in str(p) for p in images)
                    return {"geometry_repair":action(self.assert_candidate)}
                if request["phase"]=="TASK":
                    assert request["last_geometry_repair"]["connected_gain_cells"]>0
                    return {"stop":True}
                return {"end":True,"blocked":True,"reason":"Synthetic test stops after repair"}
        tasks=[{"id":"repair","start":[.55,0,2.55],"rotation":[0,0,0,1],"instruction":"Go forward."}]
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=tmp,resume=False,revisit=None,teacher="gpt",teacher_max_calls=None,max_decisions=3)
            detector=SimpleNamespace(meta={"segmentation_mode":"text"},call=lambda request:{"detections":[]})
            with patch.object(manual,"Habitat",return_value=sim), patch.object(manual,"scene",return_value=SimpleNamespace(path="test",identity=lambda:{"scene":"test"})), patch.object(manual,"select",return_value={"mapping":tasks,"evaluation":[]}), patch.object(manual,"MappingTeacher",GPT), patch.object(manual.Recorder,"save",save), patch.object(manual,"open_detector",return_value=nullcontext(detector)) as open_detector:
                manual.collect(args,cfg)
            open_detector.assert_called_once_with(ANY,Path(tmp)/"boundary_detector.log",automatic=False)
            root=Path(tmp)
            trace=manual.read_traces(root/"teacher_trajectories.jsonl")[0]
            audit=trace["decisions"][0]["geometry_repair_audit"]
            self.assertEqual(audit["status"],"applied")
            self.assertGreater(audit["connected_gain_cells"],0)
            self.assertEqual(read_json(root/"geometry_repair_audit.json"),[audit])
            self.assertTrue((root/"geometry_repairs.jsonl").is_file())
            self.assertTrue((root/audit["before_map"]).is_file())
            self.assertTrue((root/audit["after_map"]).is_file())
            self.assertTrue((root/audit["evidence_image"]).is_file())
