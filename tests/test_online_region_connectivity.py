import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from cognitive_vln.mapping.geometry import Floor, geometry
from cognitive_vln.semantic.camera_region_binding import CameraViewIndex
from cognitive_vln.semantic.online_spatial import consolidate_online_spatial
from cognitive_vln.semantic.station_review import (StationPlan, group_stations, attach_freeze,
                                                   freeze_after_exploration)


class OnlineConnectivity(unittest.TestCase):
    def setUp(self):
        nav = np.ones((12, 5), bool)
        self.floor = Floor(0, 0., .25, (0, 0), nav, ~nav, np.full(nav.shape, .5), nav)
        self.nodes = {str(i):dict(cell=[3*i+1,2], adjacent=[],clearance_m=.5) for i in range(4)}
        self.edges = {}
        for a,b in ("01","10","12","21","23","32"):
            self.nodes[a]["adjacent"].append(a+b)
            self.edges[a+b] = {"to":b}

    def group(self, groups):
        scope = dict(nodes=list(self.nodes), cells=np.argwhere(self.floor.nav).tolist(),
                     floor=0, evidence_refs=[])
        plan = StationPlan(rooms=[dict(stations=g,areas=g,id=str(i),category="bedroom",features=[])
                                  for i,g in enumerate(groups)],shown=[],areas=[dict(cells=[c for c in scope["cells"] if c[0]//3==j]) for j in range(4)])
        return group_stations("scope",scope,plan,self.nodes,self.edges,self.floor,CameraViewIndex({}))[0]

    def test_separate_same_type_and_preserve_unobserved(self):
        rooms = self.group([[0,1],[2,3]])
        self.assertEqual(len(rooms),2)
        self.assertEqual(sum(len(r["cells"]) for r in rooms.values()),60)
        self.assertTrue(all(r["status"]=="uncertain" and not r["label_evidence"] for r in rooms.values()))

    def test_no_forced_bridge(self):
        with self.assertRaisesRegex(ValueError,"disconnected"):
            self.group([[0,3],[1,2]])

    def test_exact_station_cover(self):
        for groups in ([[0,1],[1,2,3]],[[0,1],[3]],[[0,1],[2,4]]):
            with self.assertRaisesRegex(ValueError,"exactly once"):
                self.group(groups)

    def test_review_then_resume_and_attach(self):
        self.review(False)

    def test_plan_edit_recomputed_before_freeze(self):
        self.review(True)

    def review(self,edit):
        nodes,edges=geometry([self.floor])
        pose=dict(position=self.floor.xyz((2,2)),rotation_xyzw=[0,0,0,1])
        camera=dict(pose,fx=8,fy=8,cx=4,cy=4,width=8,height=8)
        frames={"f":dict(pose=pose,views={"front":dict(camera=camera,rgb="rgb.png",depth="d.npy")})}
        state=dict(working_regions={},working_portals={},revision=1,semantic_cuts={
            "B1":dict(kind="doorway",sides=["a","b"],confirmed=True,y=0.,xz=[[1.5,0.],[1.5,1.25]])})
        if edit:
            state["semantic_cuts"]={}
        agent=Mock()
        agent.store.state=state
        agent.run_tool.side_effect=lambda op,fn:fn()
        agent.run_spatial.side_effect=lambda *args:consolidate_online_spatial(*args,state)
        def answer(prompt,ctx,images):
            self.assertEqual(len(images),2)
            if edit and ctx["edit_rounds_left"]==3:
                self.assertEqual(len(ctx["scopes"]["scope_0000"]["areas"]),1)
                return dict(scene="test",edits=[dict(scope="scope_0000",op="add",
                    kind="functional",points=[[.5,0],[.5,1]])])
            self.assertEqual(len(ctx["scopes"]["scope_0000"]["areas"]),2)
            self.assertTrue(ctx["scopes"]["scope_0000"]["boundaries"]["plan_0_0" if edit else "B1"]["separates"])
            return dict(scene="test",scopes={s:[dict(id=None,category="bedroom",features=[],
                areas=[i]) for i in range(len(row["areas"]))] for s,row in ctx["scopes"].items()})
        with tempfile.TemporaryDirectory() as temp, patch(
                "cognitive_vln.mapping.teacher_mapping.MappingTeacher") as teacher:
            root=Path(temp)
            Image.new("RGB",(8,8)).save(root/"rgb.png")
            np.save(root/"d.npy",np.ones((8,8)))
            teacher.return_value.json_request.side_effect=answer
            args=(agent,root,root,{"review":{}},[],{"scene":"test"},frames,[self.floor],nodes,edges,{}, {})
            freeze_after_exploration(*args)
            saved=freeze_after_exploration(*args)
            self.assertEqual(teacher.return_value.json_request.call_count,2 if edit else 1)
            data=dict(source={},geometry=dict(nodes=nodes),semantic=dict(entities={"e":{}}))
            attach_freeze(data,saved)
            self.assertIn("e",data["semantic"]["entities"])
            if edit:
                self.assertFalse(state["semantic_cuts"])
                self.assertEqual(data["semantic"]["semantic_cuts"]["plan_0_0"]["xz"],[[1.5,0],[1.5,1.25]])
            else:
                self.assertEqual(data["semantic"]["semantic_cuts"],state["semantic_cuts"])
            self.assertEqual([len(g["cells"]) for g in data["semantic"]["regions"].values()],[30,30])
            self.assertEqual(next(iter(data["semantic"]["regions"].values()))["label_evidence"],["f:front"])
