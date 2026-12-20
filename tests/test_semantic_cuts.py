import tempfile
import unittest
from pathlib import Path
from pydantic import TypeAdapter
import numpy as np
from PIL import Image, ImageDraw
from cognitive_vln.mapping.semantic_cuts import components, edit_cuts, overlay
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.map_agent_models import BoundaryEdit


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.ref="f:front"
        self.request=dict(frame="f",joint_evidence_refs=[self.ref])
        row=dict(frame_id="f",robot_pose_world=dict(position=[0,0,0]),depth_path="d.npy",
                 camera_pose_world=dict(position=[1,1,3],rotation_xyzw=[0,0,0,1]),
                 camera_intrinsics=dict(width=101,height=101,cx=50,cy=50,fx=50,fy=50),
                 rgb_sha256="measured",depth_sha256="measured")
        self.state=dict(revision=1,evidence_index={self.ref:row})
        np.save(self.root/"d.npy",np.full((101,101),2.))
        self.line=dict(kind="functional",ref=self.ref,points=[[.25,.75],[.75,.75]],sides=["a","b"])
        nav=np.ones((10,10),bool)
        self.f=Floor(0,0.,.2,(0,0),nav,~nav,nav.astype(float),nav)
        self.cells=set(map(tuple,np.argwhere(nav)))

    def test_stair_report_requires_live_depth_for_position(self):
        from cognitive_vln.mapping.map_agent_models import StairReport
        from cognitive_vln.mapping.stair_reports import project_reports
        report=StairReport(ref=self.ref,point=[.5,.75],direction="up")
        def measure():
            return project_reports([report],self.state,self.request,self.root)[0]
        np.testing.assert_allclose(measure()["position"],[1,0,1])
        self.request.update(frame="later",route_survey={"frames":{"left":"f"}})
        self.state["evidence_index"][self.ref]["view"]="front"
        np.testing.assert_allclose(measure()["position"],[1,0,1])
        self.state["evidence_index"][self.ref].pop("depth_sha256")
        self.assertNotIn("position",measure())
        del self.request["route_survey"]
        with self.assertRaises(ValueError):
            measure()

    def apply(self,op,**kwargs):
        cuts=edit_cuts([TypeAdapter(BoundaryEdit).validate_python(dict(op=op,**kwargs))],self.state,self.request,self.root)
        self.state["semantic_cuts"]=cuts
        image=Image.new("RGB",(100,100))
        self.request["boundary_map"]=overlay(self.f,cuts,ImageDraw.Draw(image),8,(0,0),image.size)
        return cuts

    def test_room_tag_reports_verified_visits_across_cuts_once_per_frame(self):
        from copy import deepcopy
        from cognitive_vln.mapping.agent_prompts import build_joint_prompt
        from cognitive_vln.mapping.semantic_cuts import room_markers
        from cognitive_vln.semantic.candidate_resolver import evidence_fingerprint
        rows=self.state["evidence_index"]
        for ref in ("g:front","g:back"):
            row=rows[ref]=deepcopy(rows[self.ref])
            row["frame_id"]="g"
            row["robot_pose_world"]["position"]=[1.5,0,1]
        self.state["working_regions"]={"room":dict(category="kitchen",semantic_status="gpt_assessed",
            inside_evidence_refs=list(rows),evidence_fingerprints={r:evidence_fingerprint(x) for r,x in rows.items()})}
        areas={cell:int(cell[0]>=5) for cell in self.cells}
        labels={}
        room_markers(self.f,self.state,areas=areas,labels=labels)
        marker,=labels.values()
        self.assertEqual(marker["inside_visits_by_area"],{"0":[self.ref],"1":["g:front"]})
        for phase in ("TASK","POST_TASK"):
            prompt=build_joint_prompt(dict(phase=phase,room_labels=labels))
            self.assertIn("withdraw_inside_visit",prompt)
            self.assertNotIn("final plan review",prompt)
        room_markers(self.f,self.state,areas=dict.fromkeys(self.cells,0),labels=labels)
        self.assertNotIn("inside_visits_by_area",next(iter(labels.values())))

    def test_live_room_tags_use_verified_inside_positions_and_model_ids(self):
        from cognitive_vln.mapping.semantic_cuts import room_markers, draw_room_markers
        from cognitive_vln.mapping.model_context import alias_context, project_prompt_context
        from cognitive_vln.semantic.candidate_resolver import evidence_fingerprint
        row=self.state["evidence_index"][self.ref]
        rid="region_"+"a"*32
        room=dict(category="bedroom",semantic_status="gpt_assessed",
                  inside_evidence_refs=[self.ref],evidence_fingerprints={self.ref:evidence_fingerprint(row)})
        self.state["working_regions"]={rid:room}
        row["robot_pose_world"]["position"]=[1,0,1]
        labels=room_markers(self.f,self.state)
        tag,=labels
        self.assertEqual(labels[tag],(rid,"bedroom",(5,5)))
        image=Image.new("RGB",(200,228))
        draw_room_markers(image,self.f,labels,20,(0,0),[])
        self.assertIsNotNone(image.getbbox())
        ctx={"working_regions":{rid:room},"room_labels":{tag:dict(region_id=rid,category="bedroom")}}
        view,aliases=alias_context(project_prompt_context(ctx))
        self.assertEqual(aliases[view["room_labels"][tag]["region_id"]],rid)
        row["robot_pose_world"]["position"][1]=3
        self.assertFalse(room_markers(self.f,self.state))
        row["robot_pose_world"]["position"][1]=0
        room["inside_evidence_refs"]=[]
        self.assertFalse(room_markers(self.f,self.state))
        room["inside_evidence_refs"]=[self.ref]
        row["rgb_sha256"]="changed"
        self.assertFalse(room_markers(self.f,self.state))

    def test_add_confirm_update_remove_no_motion_change(self):
        before=list(self.f.neighbors((4,4)))
        cuts=self.apply("add",**self.line)
        key=next(iter(cuts))
        self.assertEqual(cuts[key]["xz"],[[0.,1.],[2.,1.]])
        parts,used=components(self.f,self.cells,cuts)
        self.assertEqual(used,{key})
        self.assertEqual(list(map(len,parts)),[50,50])
        self.assertEqual(list(self.f.neighbors((4,4))),before)
        self.assertTrue(self.request["boundary_map"][key]["separates"])
        self.assertTrue(self.apply("confirm",id=key)[key]["confirmed"])
        cuts=self.apply("update",id=key,**dict(self.line,points=[[.35,.75],[.65,.75]]))
        self.assertFalse(components(self.f,self.cells,cuts)[1])
        self.assertEqual(self.apply("remove",id=key),{})

    def test_bad_depth_no_cut(self):
        np.save(self.root/"d.npy",np.zeros((101,101)))
        cuts=self.apply("add",**self.line)
        self.assertIn("pending",next(iter(cuts.values())))
        self.assertEqual(components(self.f,self.cells,cuts),([self.cells],set()))

    def test_wrong_floor_and_unoffered_evidence(self):
        cuts=self.apply("add",**self.line)
        self.f.y=3.
        self.assertFalse(components(self.f,self.cells,cuts)[1])
        self.request["joint_evidence_refs"]=[]
        with self.assertRaises(ValueError):
            self.apply("add",**self.line)

    def test_wall_and_invalid_pixel_rejected(self):
        for fields in [dict(kind="wall"),dict(points=[[0.,.8],[1.1,.5]])]:
            with self.assertRaises(ValueError):
                TypeAdapter(BoundaryEdit).validate_python(dict(self.line,op="add",**fields))

    def test_journal_and_offline_handoff(self):
        from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState
        from cognitive_vln.semantic.offline_handoff import restore_online_semantics
        origin=MapKnowledgeState(self.root/"online","scene",{},"sensor")
        origin.register_evidence({self.ref:dict(self.state["evidence_index"][self.ref],ref=self.ref)})
        cuts=self.apply("add",**self.line)
        from cognitive_vln.mapping.map_agent import MapAgent,DEFAULTS
        from cognitive_vln.mapping.map_agent_models import JointMappingDecision
        agent=MapAgent(origin,DEFAULTS,dict(room_sufficiency=False,active_observation=False))
        joint=JointMappingDecision.model_validate(dict(
            navigation=dict(operation="STOP",purpose="complete",reason="at destination"),
            task_progress=dict(possible_goal=True),decision_summary="test",
            boundary_edits=[dict(op="add",**self.line)]))
        agent.commit_joint_proposals(joint,dict(task="test",seq=1,frame="f"),cuts=cuts)
        dest=MapKnowledgeState(self.root/"offline","scene",{},"sensor")
        restore_online_semantics(origin.root,dest)
        self.assertEqual(dest.state["semantic_cuts"],cuts)


def test_partition_tools_in_both_phases():
    from cognitive_vln.mapping.agent_prompts import build_joint_prompt
    for phase in ("TASK","POST_TASK"):
        assert "boundary_edits" in build_joint_prompt({"phase":phase})


def test_boundary_identity_survives_request_renumbering():
    from cognitive_vln.mapping.model_context import alias_context,restore_response_aliases
    a,b,c=["region_"+s*32 for s in "abc"]
    _,aliases=alias_context({"working_regions":{b:{},c:{}}})
    row=restore_response_aliases({"boundary_edits":[{"sides":["@r1","@r2"]}],
                                  "decision_summary":"inside @r2."},aliases)
    assert row["decision_summary"]=="inside "+c+"."
    line=row["boundary_edits"][0]
    assert line["sides"]==[b,c]
    view,_=alias_context({"working_regions":{a:{},b:{},c:{}},"boundary_map":{"B":line}})
    assert view["boundary_map"]["B"]["sides"]==["@r2","@r3"]
    with unittest.TestCase().assertRaises(ValueError):
        restore_response_aliases({"sides":["@r9"]},aliases)


def test_live_plan_edits_use_display_scale_padding_and_footer():
    import pytest
    from cognitive_vln.mapping.semantic_cuts import edit_partition
    from cognitive_vln.mapping.map_agent_models import MapBoundaryEdit
    from cognitive_vln.mapping.map_point import map_projection
    nav=np.ones((10,10),bool)
    floor=Floor(0,0.,.2,(-5,-5),nav,~nav,nav.astype(float),nav)
    projection=map_projection(0,(-9,-6),8,(128,124),(20,20))
    def edit(cuts,**op):
        request=dict(map_selection=projection,observed_map="grid-001.jpg",
                     boundary_map={k:{"separates":True} for k in cuts})
        return edit_partition([], [TypeAdapter(MapBoundaryEdit).validate_python(op)],
                              dict(semantic_cuts=cuts,revision=3),request,None,floor)
    cuts=edit({},op="add",kind="functional",points=[[72/128,8/124],[72/128,88/124]])
    key,=cuts
    np.testing.assert_allclose(cuts[key]["xz"],[[0,-1],[0,1]],atol=1e-8)
    shifted=edit(cuts,op="update",id=key,kind="functional",points=[[80/128,0],[80/128,90/124]])
    assert shifted!=cuts
    assert not edit(shifted,op="remove",id=key)
    confirmed=edit(cuts,op="confirm",id=key)
    with pytest.raises(ValueError,match="confirmed"):
        edit(confirmed,op="remove",id=key)
    with pytest.raises(ValueError,match="legend"):
        edit({},op="add",kind="functional",points=[[.5,0],[.5,1]])
    with pytest.raises(ValueError,match="opening"):
        edit({},op="add",kind="functional",points=[[.5,.3],[.5,.45]])
    assert floor.nav.all() and not floor.occupied.any()
