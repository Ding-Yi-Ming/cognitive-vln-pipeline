import gzip
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.official_surface import bridge_components
from cognitive_vln.semantic.official_training_map import (
    habitat_xyz, read_house, room_at, raster_navmesh, verified_cell_links,
    connected_parts, make_floors, object_targets, approach_segment, training_scenes, convert, main,
    landmark_facts, sample_by_area, door_intersection, annotated_doorways,
)


class FlatPathfinder:
    num_islands = 1

    def island_area(self, island):
        return 4.

    def build_navmesh_vertices(self, island):
        return [[0,0,0],[2,0,0],[2,0,2],[0,0,2]]

    def build_navmesh_vertex_indices(self, island):
        return [0,1,2,0,2,3]

    def snap_point(self, point, island):
        return point

    def try_step_no_sliding(self, start, end):
        return end


HOUSE = """ASCII 1.1
H fixture
L 0 1 floor 1 -1 0 0 -2 0 2 0 3 0 0 0 0 0
R 0 0 0 0 k 1 -1 0 0 -2 0 2 0 3 3 0 0 0 0
S 0 0 0 f 1 -1 0 0 0 1 0 -2 0 2 0 0 0 0 0 0 0
V 0 0 v 0 0 0 0 0 1 0 0 0
V 1 0 v 2 0 0 0 0 1 0 0 0
V 2 0 v 2 -2 0 0 0 1 0 0 0
V 3 0 v 0 -2 0 0 0 1 0 0 0
C 0 3 chair 3 chair 0 0 0 0 0
O 0 0 0 1 -1 .5 1 0 0 0 1 0 .2 .2 .5 0 0 0 0 0 0 0 0
P 0 0 -1 p 0 -1 0 0 0 2 0 0 0 0
P abc 0 0 0 1 -1 1 0 0 0 0 0
"""


class OfficialTrainingMap(unittest.TestCase):
    def test_surface_bridge_requires_a_short_reciprocal_path_inside_one_island(self):
        from types import SimpleNamespace
        nodes = {str(i): dict(position=[x, 0, 0], cell=[i, 0], adjacent=[], floor=f)
                 for i, (x, f) in enumerate(((0., 0), (2.5, 0), (2.6, 1), (6., 0)))}
        edges = {}

        def path(pf, query, island, a, b, cell, limit):
            if a[0] > b[0] and not pf:
                return None
            return [a, [1.2, 0, .2], b], 2.54

        with patch.dict("sys.modules", habitat_sim=SimpleNamespace(ShortestPath=object)), \
                patch("cognitive_vln.semantic.official_surface.local_path", path):
            self.assertEqual(bridge_components(False, nodes, edges, [0,1], .1), 0)
            self.assertEqual(bridge_components(True, nodes, edges, [0,1], .1), 1)
            self.assertEqual(bridge_components(True, nodes, edges, [0,1], .1), 0)
        self.assertEqual(set(edges), {"0>1", "1>0"})
        self.assertEqual(edges["0>1"]["path"], edges["1>0"]["path"][::-1])
        self.assertEqual(edges["0>1"]["clearance_m"], 0)

    def test_doorway_requires_an_actual_two_way_crossing(self):
        door = dict(center=np.array([0., 1., 0.]), axes=np.eye(3),
                    radii=np.array([.08, 1., .42]), region=1, category=7,
                    lo=np.array([-.08, 0, -.42]), hi=np.array([.08, 2, .42]))
        path = [[-.5, 0., 0.], [.5, 0., 0.]]
        point = [0., 0., 0.]
        self.assertEqual(door_intersection(door, path, point), point)
        for other in (np.add(path, [0., 0., .6]), np.add(path, [0., 3., 0.]),
                      [[.1,0.,0.], [.5,0.,0.]]):
            self.assertIsNone(door_intersection(door, other, point))
        nodes = {"a":dict(regions=["r"], position=path[0]),
                 "b":dict(regions=["s"], position=path[1])}
        edges = {"a>b":{"from":"a","to":"b","path":path},
                 "b>a":{"from":"b","to":"a","path":path[::-1]}}
        regions = {"r":dict(official_room_id=1, portals=[]),
                   "s":dict(official_room_id=2, portals=[])}
        data = dict(geometry=dict(nodes=nodes,edges=edges),semantic=dict(regions=regions,portals={}))
        house = dict(objects={5:door}, categories={7:("door","door")})
        cross = {"c":dict(floor=0,candidates=["r","s"],edges={"a>b":point})}
        self.assertFalse(annotated_doorways(data,house,cross))
        cross["c"]["edges"]["b>a"] = point
        self.assertEqual(annotated_doorways(data,house,cross), {5})
        self.assertEqual(regions["r"]["portals"], regions["s"]["portals"])
        self.assertEqual(len(data["semantic"]["portals"]), 1)
        self.assertEqual(len(edges), 2)

    def test_rank_strata_reproducible(self):
        areas = {str(i): i+1 for i in range(61)}
        selected = sample_by_area(areas, 13, 173)
        self.assertEqual(selected, sample_by_area(dict(reversed(list(areas.items()))), 13, 173))
        for i, scene in enumerate(selected):
            self.assertIn(int(scene), range(i*61//13, (i+1)*61//13))
        with self.assertRaises(ValueError):
            sample_by_area(areas, 62, 173)

    def test_named_landmarks_only(self):
        for name, group in (("doorframe","door"), ("remove","void"), ("bedpost","bed"),
                            ("wall","wall"), ("unknown","chair"), ("unfamiliar","misc"),
                            ("chair","unlabeled"), ("light","misc")):
            self.assertIsNone(landmark_facts(name, group))
        for name, group in (("rug","floor"), ("tv stand","furniture"), ("bath cabinet","cabinet"),
                            ("dining chair","chair")):
            self.assertEqual(landmark_facts(name, group)[0], name)
        self.assertEqual(landmark_facts("light","lighting"), ("light fixture",["light"],{}))
        self.assertEqual(landmark_facts("toilet paper dispenser","misc")[0], "toilet paper dispenser")
        self.assertEqual(landmark_facts("ladder","stairs")[0], "ladder")
        self.assertEqual(landmark_facts("white wooden chair","chair"),
                         ("chair", ["white wooden chair"], {"color":"white", "material":"wood"}))

    def test_compact_named_landmark(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"fixture.house"
            p.write_text(HOUSE.replace("3 chair 3 chair", "3 tv#stand 36 furniture"))
            data, audit = convert(read_house(p), FlatPathfinder(), "mp3d/fixture/fixture.glb")
        self.assertEqual(audit["retained_outside_detector_vocabulary"], {"tv stand":1})
        sem = data["semantic"]
        self.assertEqual(sem["regions"]["mp3d_r0_f0"]["features"], ["tv stand"])
        self.assertFalse(sem["entities"]["s00000"]["attributes"])
        self.assertFalse(audit["visual_visibility_verified"])

    def test_unnamed_house_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            base = root / "mp3d" / "fixture" / "fixture"
            base.parent.mkdir(parents=True)
            base.with_suffix(".navmesh").touch()
            house = base.with_suffix(".house")
            house.write_text(HOUSE.replace("H fixture", "H - -"))
            train = root / "train" / "train.json.gz"
            train.parent.mkdir()
            with gzip.open(train, "wt") as handle:
                json.dump({"episodes": [{"scene_id": "mp3d/fixture/fixture.glb", "episode_id": 1,
                                         "start_position": [1, 0, 1], "goals": [{"position": [1, 0, 1]}]}]}, handle)
            output = root / "output"
            args = ["--scene-root", str(root), "--train-annotation", str(train),
                    "--scene", "fixture", "--output", str(output)]
            with patch("cognitive_vln.semantic.official_training_map.open_pathfinder", return_value=FlatPathfinder()):
                main(args)
            files = json.loads((output / "manifest.json").read_text())["scenes"]["fixture"]
            data = json.loads((output / files["map"]).read_text())
            audit = json.loads((output / files["audit"]).read_text())
            self.assertEqual(audit["navigation_map_protocol"], data["source"]["navigation_map_protocol"])
            self.assertNotIn("official_conversion_audit", data)
            self.assertEqual(audit["official_objects"], 1)
            floor = Floor.load(data["floor_maps"][0])
            self.assertEqual(len(floor.links), 2 * 20 * 19 + 2 * 19 * 19)
            self.assertTrue(data["source"]["official_training_only"])
            house.write_text(HOUSE.replace("H fixture", "H wrong_scan"))
            with self.assertRaisesRegex(ValueError, "house identity mismatch"):
                main(args[:-1] + [str(root / "mismatch")])

    def test_unnamed_house_requires_matching_scan_directory(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fixture.house"
            path.write_text(HOUSE.replace("H fixture", "H - -"))
            self.assertEqual(read_house(path)["name"], "-")

    def test_house_coordinate_and_portal(self):
        np.testing.assert_allclose(habitat_xyz([1,2,3]), [1,3,-2])
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"fixture.house"
            p.write_text(HOUSE)
            h = read_house(p)
        self.assertEqual(list(h["portals"]), [0])
        np.testing.assert_allclose(h["objects"][0]["center"], [1,.5,1])
        self.assertEqual(room_at(np.array([1.,0.,1.]), h["rooms"]), 0)

    def test_raster_and_verified_links(self):
        pf = FlatPathfinder()
        points = raster_navmesh(pf, 0, .1)
        self.assertEqual(len(points), 400)
        links = verified_cell_links(pf, points)
        parts = connected_parts(points, links)
        self.assertEqual(len(parts), 1)
        floors = make_floors(points, links, parts[0], .1)
        self.assertEqual(int(floors[0].nav.sum()), 400)
        self.assertFalse(floors[0].walk.any())

    def test_wall_rejection(self):
        class Wall(FlatPathfinder):
            def try_step_no_sliding(self, start, end):
                if (start[0] < 1) != (end[0] < 1):
                    return start
                return end
        pf = Wall()
        points = raster_navmesh(pf, 0, .1)
        self.assertEqual(len(connected_parts(points, verified_cell_links(pf, points))), 2)

    def test_full_schema_and_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"fixture.house"
            p.write_text(HOUSE)
            h = read_house(p)
        data, audit = convert(h, FlatPathfinder(), "mp3d/fixture/fixture.glb")
        self.assertTrue(data["source"]["uses_reference_geometry"])
        self.assertTrue(data["source"]["official_training_only"])
        self.assertTrue(data["decision_graph"]["nodes"])
        self.assertEqual(data["semantic"]["entities"]["s00000"]["category"], "chair")
        self.assertFalse(audit["visual_visibility_verified"])
        self.assertNotIn("frames", data)
        self.assertEqual(data["source"]["navigation_map_protocol"], "navigation_only_geometry_semantics_v1")
        self.assertEqual(audit["official_objects"], 1)
        obj = data["semantic"]["entities"]["s00000"]
        self.assertTrue(obj["targets"])
        self.assertEqual(set(obj["landmark_extent"]), {"bounds_xyz", "size_xyz_m", "footprint_xz"})
        np.testing.assert_allclose(obj["landmark_extent"]["size_xyz_m"], [.4, 1., .4])
        self.assertFalse(set(obj) & {"views", "evidence_refs", "confidence", "status", "official_obb"})
        for target in obj["targets"]:
            self.assertIn("object_range_m", target)
            self.assertNotIn("visibility_method", target)
            self.assertFalse(target.get("geometry_verified", False))
        for edge in data["geometry"]["edges"].values():
            self.assertEqual(edge["status"], "geometry_verified")
            self.assertNotIn("evidence", edge)
            for event in edge.get("events", []):
                self.assertNotIn("confidence", event)
                self.assertNotEqual(event["type"], "visible_landmark")

    def test_unbound_object_is_context_without_a_navigation_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture.house"
            p.write_text(HOUSE)
            house = read_house(p)
        with patch("cognitive_vln.semantic.official_training_map.object_targets", return_value=[]):
            data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb")
        self.assertEqual(audit["entities"], 1)
        self.assertEqual(audit["unbound_entities_removed"], 1)
        self.assertEqual(audit["exported_entities"], 0)
        self.assertFalse(data["semantic"]["entities"])
        context = data["context_landmarks"]["s00000"]
        self.assertEqual(context["region"], "mp3d_r0_f0")
        self.assertEqual(context["category"], "chair")
        self.assertFalse(set(context) & {"targets", "anchor", "threshold"})
        self.assertTrue(all(not row["features"] for row in data["semantic"]["regions"].values()))
        self.assertTrue(all(not r["entities"] for r in data["semantic"]["regions"].values()))

    def test_disjoint_islands_keep_their_own_anchors_without_virtual_passages(self):
        class Islands(FlatPathfinder):
            num_islands = 2

            def build_navmesh_vertices(self, island):
                return np.asarray(super().build_navmesh_vertices(island)) + [3 * island, 0, 0]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture.house"
            p.write_text(HOUSE.replace("3 chair 3 chair", "3 door 3 door"))
            data, audit = convert(read_house(p), Islands(), "mp3d/fixture/fixture.glb")
        self.assertEqual(len(audit["region_connectivity"]["islands"]), 2)
        self.assertFalse(audit["region_connectivity"]["connected"])
        self.assertEqual(data["context_landmarks"]["s00000"]["category"], "door")
        self.assertFalse(data["semantic"]["portals"])
        floors = {i: n["floor"] for i, n in data["geometry"]["nodes"].items()}
        for g in ("geometry", "decision_graph"):
            self.assertEqual(set(floors[n] for n in data[g]["nodes"]), {0, 1})
            for edge in data[g]["edges"].values():
                self.assertEqual(floors[edge["from"]], floors[edge["to"]])

    def test_no_validation_split(self):
        with self.assertRaises(ValueError):
            training_scenes("val_unseen/val_unseen.json.gz")

    def test_all_candidates_before_export_and_region_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            p.write_text(HOUSE)
            house = read_house(p)
        data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb", split="test")
        self.assertFalse(data["source"]["official_training_only"])
        self.assertTrue(data["source"]["official_reference_only"])
        self.assertGreater(audit["approach_candidates"], 4)
        self.assertGreater(audit["exported_approaches"], 4)
        self.assertEqual(audit["exported_approaches"], len(data["semantic"]["entities"]["s00000"]["targets"]))
        region = data["semantic"]["regions"]["mp3d_r0_f0"]
        np.testing.assert_allclose(region["position"], [1,0,1])
        self.assertEqual(region["landmark_extent"]["size_xyz_m"], [2,None,2])
        self.assertEqual(region["area_m2"], 4.)
        with self.assertRaises(ValueError):
            convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb", split="test", episodes=[{}])

    def test_obb_clearance_links_and_safety(self):
        pf = FlatPathfinder()
        points = raster_navmesh(pf, 0, .1)
        links = verified_cell_links(pf, points)
        floors = make_floors(points, links, set(points), .1)
        floor = floors[0]
        obj = dict(center=np.array([1.45,.5,.55]), axes=np.eye(3), radii=np.array([.1,.5,.1]),
                   lo=np.array([1.35,0,.45]), hi=np.array([1.55,1,.65]))
        nodes = {"n":dict(position=[.55,0,.55], floor=0, adjacent=["e"], clearance_m=.5)}
        self.assertEqual(len(object_targets(obj, nodes, nodes, floors, .1, pf=pf)), 1)
        nodes["n"]["navigation_attributes"] = {"can_stop":False}
        self.assertFalse(object_targets(obj, nodes, nodes, floors, .1, pf=pf))
        nodes["n"]["navigation_attributes"] = {}
        floor.links = set()
        stats = {}
        self.assertFalse(object_targets(obj, nodes, nodes, floors, .1, pf=pf, stats=stats))
        self.assertEqual(stats["rejected_nodes"], {"unverified_cell_link": 1})
        self.assertEqual(stats["native_step_support"], {})

    def test_raster_boundary_is_not_occlusion_or_permission_to_walk(self):
        pf = FlatPathfinder()
        points = raster_navmesh(pf, 0, .1)
        floors = make_floors(points, verified_cell_links(pf, points), set(points), .1)
        floor = floors[0]
        obj = dict(center=np.array([1.45,.5,.55]), axes=np.eye(3), radii=np.array([.1,.5,.1]),
                   lo=np.array([1.35,0,.45]), hi=np.array([1.55,1,.65]))
        nodes = {"n":dict(position=[.55,0,.55], floor=0, adjacent=["e"], clearance_m=.5)}
        x, z = floor.index([.95, 0, .55])
        floor.nav[x, :] = False
        stats = {}
        self.assertFalse(object_targets(obj, nodes, nodes, floors, .1, pf=pf, stats=stats))
        self.assertEqual(stats["rejected_nodes"], {"off_navmesh_raster": 1})
        self.assertEqual(stats["nearest_rejection"]["cell"], [x, z])
        self.assertAlmostEqual(stats["nearest_rejection"]["gap_m"], .8)
        self.assertEqual(set(stats["native_step_support"]), {"n"})
        self.assertEqual(stats["clear"], 0)

        def one_way(start, end):
            return end if end[0] > start[0] else start

        with patch.object(pf, "try_step_no_sliding", side_effect=one_way):
            self.assertFalse(object_targets(obj, nodes, nodes, floors, .1, pf=pf, stats=stats))
            self.assertEqual(stats["native_step_support"], {})
        floor.occupied[x, :] = True
        self.assertFalse(object_targets(obj, nodes, nodes, floors, .1, pf=pf, stats=stats))
        self.assertEqual(stats["rejected_nodes"], {"explicit_block": 1})
        self.assertEqual(stats["native_step_support"], {})
        reason, cell, _ = approach_segment(floor, [.05, 0, .55], np.array([-.3, .55]), .5, floor.blocked)
        self.assertIsNone(reason)
        floor.nav[0, z] = True
        floor.links.add(((0, z), (1, z)))
        reason, cell, _ = approach_segment(floor, [.05, 0, .55], np.array([-.3, .55]), .1, floor.blocked)
        self.assertEqual(reason, "outside_raster")
        self.assertLess(cell[0], 0)

    def test_reference_partition(self):
        from cognitive_vln.semantic.official_training_map import full_splits
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scenes = [f"mp3d/s{i}/s{i}.glb" for i in range(90)]
            for scene in scenes:
                path = (root/scene).with_suffix(".house")
                path.parent.mkdir(parents=True)
                path.touch()
            val_path = root/"val_unseen"/"val_unseen.json.gz"
            val_path.parent.mkdir()
            with gzip.open(val_path,"wt") as f:
                json.dump({"episodes":[{"scene_id":s} for s in scenes[61:72]]}, f)
            splits = full_splits(root, scenes[:61], val_path)
            self.assertEqual(set(splits["test"]), set(scenes[72:]))
            with self.assertRaises(ValueError):
                full_splits(root, scenes[1:62], val_path)

    def test_vertical_translation_preserves_official_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            p.write_text(HOUSE)
            house = read_house(p)
        obj = house["objects"][0]
        def bindings():
            data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb")
            self.assertEqual(audit["approach_outcomes"], {"kept": 1})
            stats = audit["approach_stages"]["s00000"]
            self.assertEqual(stats["clear"], audit["approach_candidates"])
            self.assertEqual(stats["exported"], audit["exported_approaches"])
            return data["semantic"]["entities"]["s00000"]["targets"]
        expected = bindings()
        for shift in (4., -8.):
            for k in ("center", "lo", "hi"):
                obj[k][1] += shift
            self.assertEqual(bindings(), expected)

    def test_official_uses_final_navigation_pruning_once(self):
        from cognitive_vln.semantic.compact_map import compact_navigation_map
        from cognitive_vln.semantic.navigation_protocol import NAVIGATION_POLICIES
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            base = HOUSE.replace("O 0 0 0 1 -1", "O 0 0 0 .45 -1")
            for x, reason in [(".45", "binding_competition"), (".55", "nearby_duplicate")]:
                p.write_text(base + f"O 1 0 0 {x} -1 .5 1 0 0 0 1 0 .2 .2 .5 0 0 0 0 0 0 0 0\n")
                data, audit = convert(read_house(p), FlatPathfinder(), "mp3d/fixture/fixture.glb")
                self.assertEqual(data, compact_navigation_map(data))
                self.assertTrue(NAVIGATION_POLICIES.items() <= data["source"].items())
                self.assertEqual(audit["approach_outcomes"], {"kept": 1, reason: 1})
                lost = audit["approach_stages"]["s00001"]
                self.assertGreater(lost["clear"], 0)
                self.assertEqual(lost["node_name_wins"] == 0, reason == "binding_competition")
                self.assertEqual(lost["direction_wins"] == 0, reason == "binding_competition")
                self.assertEqual(lost["exported"], 0)
                self.assertEqual(audit["pruning"]["reflections"], {})
                self.assertEqual(audit["region_connectivity"]["represented_regions"], 1)
                self.assertEqual(data["semantic"]["regions"]["mp3d_r0_f0"]["entities"], ["s00000"])
                for node in data["geometry"]["nodes"].values():
                    self.assertNotIn("s00001", node["entities"])

    def test_projected_contacts_require_clear_links_and_center_primary(self):
        nav = np.ones((22, 22), dtype=bool)
        links = {tuple(sorted(((x, z), (x+dx, z+dz))))
                 for x, z in np.ndindex(nav.shape) for dx, dz in ((0, 1), (1, 0), (1, 1), (1, -1))}
        floor = Floor(0, 0, .1, (0, 0), nav.copy(), ~nav, nav.astype(float), nav, links=links)
        obj = dict(center=np.array([1.05, 3., 1.05]), axes=np.eye(3), radii=np.array([.6, .1, .1]),
                   lo=np.array([.45, 2.9, .95]), hi=np.array([1.65, 3.1, 1.15]))
        nodes = {k: dict(position=floor.xyz(cell), floor=0, adjacent=["e"])
                 for k, cell in [("tip", (3, 10)), ("center", (10, 6))]}
        pf = FlatPathfinder()
        targets = object_targets(obj, nodes, nodes, [floor], .1, pf=pf)
        self.assertEqual([t["node"] for t in targets if t["approach_role"] == "primary"], ["center"])
        floor.occupied[10, 8] = True
        stats = {}
        target, = object_targets(obj, ["center"], nodes, [floor], .1, pf=pf, stats=stats)
        self.assertEqual(stats["alternate_contact"], 1)
        self.assertNotIn("nearest_rejection", stats)
        self.assertGreater(target["approach_range_m"], .3)
        self.assertFalse(target.get("geometry_verified"))
        floor.occupied[:, 8] = True
        self.assertFalse(object_targets(obj, ["center"], nodes, [floor], .1, pf=pf))
        floor.occupied[:] = False
        floor.occupied[10, 6] = True
        self.assertFalse(object_targets(obj, ["center"], nodes, [floor], .1, pf=pf))
