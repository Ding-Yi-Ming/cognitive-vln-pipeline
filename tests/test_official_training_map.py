import gzip
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.official_surface import bridge_components
from cognitive_vln.semantic.official_walls import WallIndex, instance_surfaces
from cognitive_vln.semantic.official_training_map import (
    habitat_xyz, read_house, room_at, raster_navmesh, verified_cell_links,
    connected_parts, make_floors, object_targets, object_floor, training_scenes, convert, main,
    landmark_facts, sample_by_area, door_intersection, annotated_doorways, context_landmarks,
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
        with patch.object(WallIndex, "crosses", return_value=True):
            data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb")
        self.assertEqual(audit["approach_outcomes"], {"wall_separated": 1})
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
        door = data["semantic"]["entities"]["s00000"]
        self.assertEqual(door["category"], "door")
        self.assertTrue(door["targets"])
        self.assertFalse(data["semantic"]["portals"])
        floors = {i: n["floor"] for i, n in data["geometry"]["nodes"].items()}
        for g in ("geometry", "decision_graph"):
            self.assertEqual(set(floors[n] for n in data[g]["nodes"]), {0, 1})
            for edge in data[g]["edges"].values():
                self.assertEqual(floors[edge["from"]], floors[edge["to"]])

    def test_no_validation_split(self):
        with self.assertRaises(ValueError):
            training_scenes("val_unseen/val_unseen.json.gz")

    def test_landing_export_and_region_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            p.write_text(HOUSE)
            house = read_house(p)
        data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb", split="test")
        self.assertFalse(data["source"]["official_training_only"])
        self.assertTrue(data["source"]["official_reference_only"])
        self.assertEqual(audit["approach_candidates"], audit["exported_approaches"])
        self.assertEqual(audit["exported_entities"], 1)
        obj = data["semantic"]["entities"]["s00000"]
        self.assertEqual(obj["anchor"], obj["targets"][0]["node"])
        self.assertEqual([t["node"] for t in obj["targets"]],
                         [q["node"] for q in audit["approach_stages"]["s00000"]["landings"]])
        for t in obj["targets"]:
            self.assertIn("s00000", data["geometry"]["nodes"][t["node"]]["entities"])
        self.assertEqual(audit["exported_approaches"], len(data["semantic"]["entities"]["s00000"]["targets"]))
        region = data["semantic"]["regions"]["mp3d_r0_f0"]
        np.testing.assert_allclose(region["position"], [1,0,1])
        self.assertEqual(region["landmark_extent"]["size_xyz_m"], [2,None,2])
        self.assertEqual(region["area_m2"], 4.)
        with self.assertRaises(ValueError):
            convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb", split="test", episodes=[{}])

    def test_surface_annotations_are_geometry_only_and_fixtures_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            p.write_text(HOUSE)
            house = read_house(p)
        removed = [("wall", "wall"), ("wall behind door", "wall"),
                   ("ceiling", "ceiling"), ("roof", "ceiling"),
                   ("floor", "floor"), ("shower wall", "shower"), ("tiled floor", "misc")]
        kept = [("ceiling fan", "objects"), ("ceiling light", "lighting"), ("wall art", "picture"),
                ("wall clock", "objects"), ("floor lamp", "lighting"), ("rug", "floor"),
                ("carpet", "floor"), ("bath mat", "floor"), ("door", "door"),
                ("window", "window"), ("stairs", "stairs")]
        house["categories"] = dict(enumerate(removed + kept))
        house["objects"] = {i: dict(house["objects"][0], category=i) for i in house["categories"]}
        for name, group in removed:
            self.assertIsNone(landmark_facts(name, group))
        landmarks = context_landmarks(house, {}, {}, {}, {}, {"reflections": []})
        self.assertEqual([o["name"] for o in landmarks.values()], [name for name, _ in kept])
        self.assertEqual(len(house["objects"]), len(removed + kept))

    def test_nearest_stop_can_have_a_different_room_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            p.write_text(HOUSE)
            house = read_house(p)
        # A staircase spanning several levels can own an item on a landing
        # which the floor raster assigns to an adjacent room.
        house["rooms"][1] = dict(house["rooms"][0], label="s", polygons=[],
                                 lo=np.array([0., -5., 0.]), hi=np.array([2., -1., 2.]))
        house["objects"][0]["region"] = 1
        data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb")
        stage = audit["approach_stages"]["s00000"]
        self.assertEqual((stage["annotated_room"], stage["landing_room"]), (1, 0))
        self.assertEqual(stage["same_room"], 0)
        self.assertEqual(stage["floor_y"], 0.)
        self.assertEqual(stage["node"], data["semantic"]["entities"]["s00000"]["anchor"])

    def test_nearest_uses_existing_safe_nodes_not_contact_raster(self):
        pf = FlatPathfinder()
        points = raster_navmesh(pf, 0, .1)
        floors = make_floors(points, verified_cell_links(pf, points), set(points), .1)
        floor = floors[0]
        obj = dict(center=np.array([1.45, .5, .55]), axes=np.eye(3), radii=np.array([.1, .5, .1]))
        nodes = {n: dict(position=[x, y, .55], floor=0, adjacent=["e"])
                 for n, x, y in (("near", .75, 0), ("far", .55, 0), ("upstairs", 1.45, 3))}
        # Missing travel cells in front of a sink do not invalidate the stop.
        floor.nav[floor.index([.95, 0, .55])[0], :] = False
        def bind():
            return object_targets(obj, nodes, nodes, floors, floor_y=0., walls=WallIndex([]))
        self.assertEqual([t["node"] for t in bind()], ["near"])
        self.assertEqual([t["approach_role"] for t in bind()], ["primary"])
        nodes["near"]["navigation_attributes"] = {"can_stop": False}
        self.assertEqual([t["node"] for t in bind()], ["far"])
        nodes["far"]["navigation_attributes"] = {"can_traverse": False}
        self.assertFalse(bind())
        nodes["far"]["navigation_attributes"] = {}
        floor.occupied[floor.index(nodes["far"]["position"])] = True
        self.assertFalse(bind())

    def test_wall_blocks_nearest_but_not_other_side_or_another_storey(self):
        pf = FlatPathfinder()
        points = raster_navmesh(pf, 0, .1)
        floors = make_floors(points, verified_cell_links(pf, points), set(points), .1)
        obj = dict(center=np.array([1.05, .5, .55]), axes=np.eye(3), radii=np.array([.1, .5, .1]))
        nodes = {n: dict(position=[x, 0, .55], floor=0, adjacent=["e"])
                 for n, x in (("near", .75), ("far", 1.75))}
        wall = np.array([[[.85, 0., .35], [.85, 2., .35], [.85, 0., .75]]])
        stats = {}
        targets = object_targets(obj, nodes, nodes, floors, floor_y=0., walls=WallIndex(wall), stats=stats)
        self.assertEqual(stats["wall_rejections"], ["near"])
        self.assertEqual([t["node"] for t in targets], ["far"])
        self.assertFalse(object_targets(obj, ["near"], nodes, floors, floor_y=0., walls=WallIndex(wall)))
        for shift in [[0, 3, 0], [0, 0, .6], [.4, 0, 0]]:
            targets = object_targets(obj, nodes, nodes, floors, floor_y=0., walls=WallIndex(wall + shift))
            self.assertEqual([t["node"] for t in targets], ["near"])
        self.assertTrue(WallIndex(wall).crosses([.85, 0., .1], [.85, 1.2]))

    def test_distant_reference_never_turns_into_a_near_landing(self):
        nav = np.ones((160, 20), dtype=bool)
        floor = Floor(0, 0, .1, (0, 0), nav.copy(), ~nav, nav.astype(float), nav, links=set())
        obj = dict(center=np.array([1., 1., .5]), axes=np.eye(3), radii=np.array([.1, .5, .1]))
        nodes = {n: dict(position=[x, 0., .5], floor=0, adjacent=["e"])
                 for n, x in (("behind", .5), ("distant", 13.49))}
        wall = WallIndex([[[.75, 0, 0], [.75, 2, 0], [.75, 0, 1]]])
        stats = {}
        remote, = object_targets(obj, nodes, nodes, [floor], floor_y=0., walls=wall, stats=stats)
        self.assertEqual((remote["node"], remote["approach_quality"]), ("distant", "nearest"))
        self.assertGreater(remote["approach_range_m"], 3.)
        self.assertEqual(stats["wall_rejections"], ["behind"])
        self.assertEqual(stats["local"], 1)
        nodes["distant"]["position"][0] = 3.
        target, = object_targets(obj, nodes, nodes, [floor], floor_y=0., walls=wall)
        self.assertEqual(target["approach_quality"], "nearest")
        self.assertEqual(target["node"], "distant")
        nodes["farther"] = dict(position=[3.5, 0., .5], floor=0, adjacent=["e"])
        self.assertEqual(object_targets(obj, nodes, nodes, [floor], floor_y=0., walls=wall), [target])

    def test_official_surface_binding_checks_walls_not_ground_and_selects_directions(self):
        from cognitive_vln.semantic.official_training_map import bind_measured_surfaces
        from cognitive_vln.semantic.compact_map import _select_node_landmarks
        nav = np.ones((90, 30), dtype=bool)
        floor = Floor(0, 0, .1, (0, 0), nav.copy(), ~nav, nav.astype(float), nav, links=set())
        nodes = {key: dict(position=[x, y, 1.05], floor=0, adjacent=["e"], regions=[region],
                           cell=[int(x * 10), 10]) for key, x, y, region in (
            ("left", 1.95, 0, "a"), ("also_left", 1.65, 0, "a"), ("right", 6.05, 0, "a"),
            ("remote", 7.25, 0, "a"), ("upstairs", 6.15, 3, "a"), ("other_room", 6.25, 0, "b"))}
        region = {"a": dict(floor=0, nodes=list(nodes))}
        points = np.array([[x, y, 1.05] for x in (2.5, 5.5) for y in (.5, .6, .7)])
        def collect(walls):
            obj = dict(official_object_id=0, position=[4., .5, 1.05], region="a", status="confirmed",
                       anchor="left", category="bed", bounds_xyz=[[2.5, 0, 1], [5.5, 1, 1.1]], targets=[])
            stats = dict(floor_y=0, wall_rejections=[])
            with patch("cognitive_vln.semantic.official_training_map.instance_surfaces", return_value=[(0, points)]):
                bind_measured_surfaces({"wall_mesh": Path(__file__)}, {"bed": obj}, {"bed": stats},
                                       nodes, region, [floor], walls)
            first = {t["node"] for t in obj["targets"]}
            _select_node_landmarks({"bed": obj}, {}, {}, nodes)
            return first, {t["node"] for t in obj["targets"]}
        self.assertEqual(collect(WallIndex([])), ({"left", "also_left", "right"}, {"left", "right"}))
        wall = WallIndex([[[5.75, 0, .6], [5.75, 2, .6], [5.75, 0, 1.5]]])
        self.assertEqual(collect(wall)[1], {"left"})
        floor.free[57, :] = False
        floor.occupied[57, :] = True
        self.assertEqual(collect(WallIndex([]))[1], {"left", "right"})
        floor.occupied[60, :] = True
        self.assertEqual(collect(WallIndex([]))[1], {"left"})

    def test_room_side_fixture_vertex_can_be_bound_but_not_through_a_wall(self):
        from cognitive_vln.semantic.official_training_map import exposed_surface_seed
        nav = np.ones((20, 20), dtype=bool)
        floor = Floor(0, 0, .1, (0, 0), nav, ~nav, nav.astype(float), nav)
        obj = dict(position=[1., 1., .5], region="room", anchor=None)
        regions = {"room": {"official_room_id": 1}}
        stats = dict(instance="window", floor_y=0., wall_rejections=["here"])
        nodes = {"here": dict(position=[.5, 0., .5], floor=0, regions=["room"], adjacent=["e"]),
                 "upstairs": dict(position=[.8, 3., .5], floor=0, regions=["room"], adjacent=["e"])}
        wall = WallIndex([[[.95, 0, 0], [.95, 2, 0], [.95, 0, 1]]])
        for x in [1., .9]:
            surface = np.array([[x, .8, .5], [x, 1., .6], [x, 1.2, .4]])
            exposed_surface_seed(obj, surface, stats, nodes, regions, [floor], wall)
            self.assertEqual(obj["anchor"], "here" if x < .95 else None)
        self.assertEqual(stats["landings"][0]["method"], "exposed_mesh_vertex")
        self.assertEqual(stats["wall_rejections"], [])

    def test_wall_mesh_uses_instance_id_and_converts_axes(self):
        import struct
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan_semantic.ply"
            header = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
                      "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                      "property uchar green\nproperty uchar blue\nelement face 1\n"
                      "property list uchar int vertex_indices\nproperty int object_id\nend_header\n")
            with path.open("wb") as f:
                f.write(header.encode())
                for p in [[1, -2, 0], [1, -2, 2], [1, -3, 0]]:
                    f.write(struct.pack("<fffBBB", *p, 0, 0, 0))
                f.write(struct.pack("<Biiii", 3, 0, 1, 2, 7))
            house = dict(wall_mesh=path, objects={7: dict(category=3)}, categories={3: ("wall", "wall")})
            surfaces = dict(instance_surfaces(path, {7, 8}))
            self.assertEqual(set(surfaces), {7})
            np.testing.assert_allclose(surfaces[7], [[1, 0, 2], [1, 2, 2], [1, 0, 3]])
            self.assertTrue(WallIndex.from_house(house).crosses([0., 0., 2.4], [2., 2.4]))
            house["categories"][3] = ("cabinet", "cabinet")
            self.assertFalse(WallIndex.from_house(house).crosses([0., 0., 2.4], [2., 2.4]))
            house["categories"][3] = ("wall", "wall")
            path.write_bytes(b"malformed")
            with self.assertRaises(ValueError):
                WallIndex.from_house(house)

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

    def test_vertical_translation_preserves_bindings_only_inside_the_same_storey(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            p.write_text(HOUSE)
            house = read_house(p)
        obj = house["objects"][0]
        def bindings():
            data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb")
            self.assertEqual(audit["approach_outcomes"], {"kept": 1})
            stats = audit["approach_stages"]["s00000"]
            self.assertEqual(stats["node"], data["semantic"]["entities"]["s00000"]["anchor"])
            self.assertEqual(stats["exported"], audit["exported_approaches"])
            return data["semantic"]["entities"]["s00000"]["targets"]
        expected = bindings()
        for shift in (1.8, -1.8):
            for k in ("center", "lo", "hi"):
                obj[k][1] += shift
            self.assertEqual(bindings(), expected)
        # An object entirely beyond the annotated room cannot be assigned
        # to its old floor solely on the strength of that room number.
        for shift in (4., -8.):
            for k in ("center", "lo", "hi"):
                obj[k][1] += shift
            data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb")
            self.assertEqual(audit["approach_outcomes"], {"no_floor_node": 1})
            self.assertIn("s00000", data["context_landmarks"])

    def test_same_name_instances_preserve_their_last_landing(self):
        from cognitive_vln.semantic.compact_map import compact_navigation_map
        from cognitive_vln.semantic.navigation_protocol import NAVIGATION_POLICIES
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            base = HOUSE.replace("O 0 0 0 1 -1", "O 0 0 0 .45 -1")
            for x in (".45", ".55"):
                p.write_text(base + f"O 1 0 0 {x} -1 .5 1 0 0 0 1 0 .2 .2 .5 0 0 0 0 0 0 0 0\n")
                data, audit = convert(read_house(p), FlatPathfinder(), "mp3d/fixture/fixture.glb")
                self.assertEqual(data, compact_navigation_map(data))
                self.assertTrue(NAVIGATION_POLICIES.items() <= data["source"].items())
                sem = data["semantic"]
                self.assertEqual(set(sem["entities"]) | set(data["context_landmarks"]), {"s00000", "s00001"})
                self.assertEqual(set(sem["regions"]["mp3d_r0_f0"]["entities"]), set(sem["entities"]))
                used = set()
                for eid, obj in sem["entities"].items():
                    stops = [t["node"] for t in obj["targets"]]
                    self.assertEqual(len(stops), 1)  # no surface in this fixture
                    used.update(stops)
                    self.assertEqual(stops[0], obj["anchor"])
                    for n in stops:
                        self.assertIn(eid, data["geometry"]["nodes"][n]["entities"])
                if x == ".45":
                    self.assertEqual(audit["approach_outcomes"], {"kept": 2})
                    self.assertEqual(len(data["context_landmarks"]), 0)
                    self.assertEqual(len(used), 1)

    def test_stair_object_uses_local_tread_without_binding_to_another_flight(self):
        room = dict(label="s", polygons=[(0., None)])
        obj = dict(center=np.array([0., 2.35, 0.]), lo=np.array([-.1, 1.76, -.1]))
        steps = [[.1, 3.2, 0.], [.3, .78, 0.], [.9, 0., 0.]]
        self.assertEqual(object_floor(obj, room, steps), .78)
        self.assertIsNone(object_floor(obj, room, [[0., 4., 0.], [0., -2., 0.]]))
        self.assertEqual(object_floor(obj, dict(room, label="b"), steps), 0.)
        self.assertFalse(object_targets(obj, [], {}, [], floor_y=None, walls=WallIndex([])))

    def test_nearest_footprint_beats_nearest_center_and_floor_is_room_relative(self):
        nav = np.ones((22, 22), dtype=bool)
        floor = Floor(0, 0, .1, (0, 0), nav.copy(), ~nav, nav.astype(float), nav, links=set())
        obj = dict(center=np.array([1.05, 2.5, 1.05]), axes=np.eye(3), radii=np.array([.6, .1, .1]))
        nodes = {k: dict(position=floor.xyz(cell), floor=0, adjacent=["e"])
                 for k, cell in [("tip", (3, 10)), ("center", (10, 6))]}
        polygon = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
        room = dict(polygons=[(0., polygon), (3., polygon)])
        y = object_floor(obj, room)
        self.assertEqual(y, 0.)
        target, = object_targets(obj, nodes, nodes, [floor], floor_y=y, walls=WallIndex([]))
        self.assertEqual(target["node"], "tip")
        self.assertFalse(target.get("geometry_verified"))
        self.assertAlmostEqual(target["approach_range_m"], .1)
        obj["center"][1] += 3.
        self.assertEqual(object_floor(obj, room), 3.)
        self.assertFalse(object_targets(obj, nodes, nodes, [floor], floor_y=3., walls=WallIndex([])))
