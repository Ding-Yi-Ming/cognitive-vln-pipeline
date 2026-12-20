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

    def test_freeze_uses_explicit_areas_without_model_or_extra_review(self):
        self.freeze_case(False)

    def test_conflicting_room_claims_do_not_receive_a_guessed_label(self):
        self.freeze_case(True)

    def freeze_case(self,conflict):
        from cognitive_vln.semantic.candidate_resolver import evidence_fingerprint
        from cognitive_vln.semantic.evidence_registry import evidence_registry
        nodes,edges=geometry([self.floor])
        frames={}
        for frame, cell in (("f",(2,2)),("g",(9,2))):
            pose=dict(position=self.floor.xyz(cell),rotation_xyzw=[0,0,0,1])
            camera=dict(pose,fx=8,fy=8,cx=4,cy=4,width=8,height=8)
            frames[frame]=dict(pose=pose,views={"front":dict(camera=camera,rgb="rgb.png",depth="d.npy")})
        state=dict(working_regions={},working_portals={},revision=1,semantic_cuts={} if conflict else {
            "B1":dict(kind="doorway",sides=["a","b"],confirmed=True,y=0.,xz=[[1.5,0.],[1.5,1.25]])})
        agent=Mock()
        agent.store.state=state
        agent.run_spatial.side_effect=lambda *args:consolidate_online_spatial(*args,state)
        with tempfile.TemporaryDirectory() as temp, patch(
                "cognitive_vln.mapping.teacher_mapping.MappingTeacher",side_effect=AssertionError("extra review")):
            root=Path(temp)
            Image.new("RGB",(8,8)).save(root/"rgb.png")
            np.save(root/"d.npy",np.ones((8,8)))
            rows=evidence_registry(frames,root=root)
            for rid,ref,category in (("a","f:front","bedroom"),("b","g:front","kitchen")):
                state["working_regions"][rid]=dict(category=category,features=[],semantic_status="gpt_assessed",
                    evidence_refs=[ref],evidence_fingerprints={ref:evidence_fingerprint(rows[ref])})
            from cognitive_vln.semantic.online_spatial_plan import footprint
            state["area_bindings"]={"0":dict(cell=.25,parts=[
                dict(region_id=rid,runs=footprint(self.floor,[tuple(c) for c in np.argwhere(self.floor.nav)
                     if (c[0]<6)==(rid=="b")])) for rid in ("a","b")])}
            args=(agent,root,root,{"review":{}},[],{"scene":"test"},frames,[self.floor],nodes,edges,{}, {})
            freeze_after_exploration(*args)
            saved=freeze_after_exploration(*args)
            agent.run_spatial.assert_called_once()
            agent.run_tool.assert_not_called()
            data=dict(source={},geometry=dict(nodes=nodes),semantic=dict(entities={"e":{}}))
            attach_freeze(data,saved)
            self.assertIn("e",data["semantic"]["entities"])
            audit=data["source"]["joint_spatial_portal_audit"]
            self.assertEqual(audit["offline_reanalysis_calls"],0)
            self.assertEqual(data["semantic"]["semantic_cuts"],state["semantic_cuts"])
            rooms=data["semantic"]["regions"]
            self.assertEqual(sum(len(g["cells"]) for g in rooms.values()),60)
            if conflict:
                self.assertEqual(len(rooms),1)
                room=next(iter(rooms.values()))
                self.assertEqual((room["category"],room["status"],room["label_evidence"]),("area","uncertain",[]))
                self.assertEqual(set(audit["unresolved_online_regions"]),{"a","b"})
            else:
                self.assertEqual(set(rooms),{"a","b"})
                self.assertEqual(rooms["a"]["identity_evidence_refs"],["f:front"])
                self.assertEqual(rooms["b"]["identity_evidence_refs"],["g:front"])
                self.assertEqual(rooms["b"]["category"],"kitchen")
                self.assertEqual(rooms["b"]["status"],"confirmed")
