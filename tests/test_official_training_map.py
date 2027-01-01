import gzip
import json
import tempfile
import struct
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.official_surface import bridge_components
from cognitive_vln.semantic.official_walls import WallIndex, instance_surfaces
from cognitive_vln.semantic.official_training_map import (
    habitat_xyz, read_house, room_at, raster_navmesh, verified_cell_links,
    connected_parts, make_floors, object_targets, GroundSurface, wall_clear_contacts,
    training_scenes, convert, main,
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
C 9000 3 floor 3 floor 0 0 0 0 0
O 9000 0 9000 1 -1 0 1 0 0 0 1 0 1 1 0 0 0 0 0 0 0 0 0
C 9001 3 ceiling 3 ceiling 0 0 0 0 0
O 9001 0 9001 1 -1 3 1 0 0 0 1 0 1 1 0 0 0 0 0 0 0 0 0
"""


def write_mesh(path, house):
    xyz, faces = [], []
    signs = np.asarray(list(product((-1, 1), repeat=3)))
    triangles = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
                 (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                 (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    for label, obj in house['objects'].items():
        first = len(xyz)
        points = obj['center'] + (signs * obj['radii']) @ obj['axes']
        xyz.extend(points[:, [0, 2, 1]] * [1, -1, 1])
        faces.extend((a+first, b+first, c+first, label) for a, b, c in triangles)
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(xyz))+'\n'
              'property float x\nproperty float y\nproperty float z\nproperty uchar red\n'
              'property uchar green\nproperty uchar blue\nelement face '+str(len(faces))+'\n'
              'property list uchar int vertex_indices\nproperty int object_id\nend_header\n')
    with path.open('wb') as f:
        f.write(header.encode())
        for point in xyz:
            f.write(struct.pack('<fffBBB', *point, 0, 0, 0))
        for face in faces:
            f.write(struct.pack('<Biiii', 3, *face))
    return np.asarray(xyz)[np.asarray([f[:3] for f in faces])][..., [0, 2, 1]] * [1, 1, -1]


def write_triangles(path, triangles, labels):
    triangles = np.asarray(triangles).reshape(-1, 3, 3)
    xyz = triangles.reshape(-1, 3)[:, [0, 2, 1]] * [1, -1, 1]
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(xyz))+'\n'
              'property float x\nproperty float y\nproperty float z\nproperty uchar red\n'
              'property uchar green\nproperty uchar blue\nelement face '+str(len(triangles))+'\n'
              'property list uchar int vertex_indices\nproperty int object_id\nend_header\n')
    with Path(path).open('wb') as f:
        f.write(header.encode())
        for point in xyz:
            f.write(struct.pack('<fffBBB', *point, 0, 0, 0))
        for i, label in enumerate(labels):
            f.write(struct.pack('<Biiii', 3, 3*i, 3*i+1, 3*i+2, int(label)))


class OfficialTrainingMap(unittest.TestCase):
    def setUp(self):
        self.mesh_root = tempfile.TemporaryDirectory()
        self.addCleanup(self.mesh_root.cleanup)

    def fixture_house(self, path):
        house = read_house(path)
        mesh = Path(self.mesh_root.name) / 'fixture_semantic.ply'
        write_mesh(mesh, house)
        house['wall_mesh'] = mesh
        return house

    def bind_surface(self, xyz, nodes, *, walls=None, floors=None, stats=None, ground=None):
        nav = np.ones((120, 40), dtype=bool)
        if floors is None:
            floors = [Floor(i, float(np.median([n['position'][1] for n in nodes.values()
                                               if n['floor'] == i])), .1, (0, 0),
                            nav.copy(), np.zeros_like(nav), nav.astype(float), nav.copy(), links=set())
                      for i in sorted({n['floor'] for n in nodes.values()})]
        obj = dict(center=np.asarray(xyz).mean(axis=0))
        path = Path(self.mesh_root.name) / 'surface_semantic.ply'
        house = dict(objects={i: dict(center=np.asarray(point), radii=np.full(3, 1e-5), axes=np.eye(3))
                              for i, point in enumerate(xyz)})
        target = write_mesh(path, house)
        write_triangles(path, target, [0]*len(target))
        xyz = dict(instance_surfaces(path, {0}))[0]
        return object_targets(obj, xyz, nodes, nodes, floors,
                              walls=walls if walls is not None else WallIndex([]), stats=stats,
                              ground=ground)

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
            data, audit = convert(self.fixture_house(p), FlatPathfinder(), "mp3d/fixture/fixture.glb")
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
            write_mesh(base.with_name("fixture_semantic.ply"), read_house(house))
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
            self.assertEqual(audit["official_objects"], 3)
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
            self.assertEqual(self.fixture_house(path)["name"], "-")

    def test_house_coordinate_and_portal(self):
        np.testing.assert_allclose(habitat_xyz([1,2,3]), [1,3,-2])
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"fixture.house"
            p.write_text(HOUSE)
            h = self.fixture_house(p)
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
            h = self.fixture_house(p)
        data, audit = convert(h, FlatPathfinder(), "mp3d/fixture/fixture.glb")
        self.assertTrue(data["source"]["uses_reference_geometry"])
        self.assertTrue(data["source"]["official_training_only"])
        self.assertTrue(data["decision_graph"]["nodes"])
        self.assertEqual(data["semantic"]["entities"]["s00000"]["category"], "chair")
        self.assertFalse(audit["visual_visibility_verified"])
        self.assertNotIn("frames", data)
        self.assertEqual(data["source"]["navigation_map_protocol"], "navigation_only_geometry_semantics_v1")
        self.assertEqual(audit["official_objects"], 3)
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
            house = self.fixture_house(p)
        with patch('cognitive_vln.semantic.official_training_map.wall_clear_contacts',
                   side_effect=lambda point, contacts, walls, **kwargs: np.zeros(len(contacts), dtype=bool)):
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
            data, audit = convert(self.fixture_house(p), Islands(), "mp3d/fixture/fixture.glb")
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
            house = self.fixture_house(p)
        data, audit = convert(house, FlatPathfinder(), "mp3d/fixture/fixture.glb", split="test")
        self.assertFalse(data["source"]["official_training_only"])
        self.assertTrue(data["source"]["official_reference_only"])
        self.assertGreaterEqual(audit["approach_candidates"], audit["exported_approaches"])
        self.assertEqual(audit["approach_stages"]["s00000"]["before_selection"], audit["approach_candidates"])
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
            house = self.fixture_house(p)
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
            house = self.fixture_house(p)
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

    def test_binding_requires_safe_existing_nodes_not_contact_raster(self):
        nodes = {'near': dict(position=[.75, 0., .55], floor=0, adjacent=['e']),
                 'far': dict(position=[.55, 0., .55], floor=0, adjacent=['e'])}
        xyz = np.array([[1.35, .5, .55], [1.55, .5, .55]])
        self.assertEqual({t['node'] for t in self.bind_surface(xyz, nodes)}, {'near', 'far'})
        nodes['near']['navigation_attributes'] = {'can_stop': False}
        self.assertEqual([t['node'] for t in self.bind_surface(xyz, nodes)], ['far'])
        nodes['far']['navigation_attributes'] = {'can_traverse': False}
        self.assertFalse(self.bind_surface(xyz, nodes))
        nodes['far']['navigation_attributes'] = {}
        nodes['far']['generated_for_approach'] = True
        self.assertFalse(self.bind_surface(xyz, nodes))

    def test_wall_checks_each_real_contact_and_not_an_obb(self):
        nodes = {'here': dict(position=[.5, 0., .5], floor=0, adjacent=['e'])}
        wall = WallIndex([[[.95, 0., 0.], [.95, 2., 0.], [.95, 0., 1.]]])
        blocked = np.array([[1., .8, .5], [1., 1., .6], [1., 1.2, .4]])
        self.assertFalse(self.bind_surface(blocked, nodes, walls=wall))
        exposed = np.vstack([blocked, [.9, 1., .5]])
        self.assertEqual([t['node'] for t in self.bind_surface(exposed, nodes, walls=wall)], ['here'])

    def test_surface_search_continues_past_a_blocked_contact_batch(self):
        nodes = {'here': dict(position=[.5, 0., .5], floor=0, adjacent=['e'])}
        wall = WallIndex([[[.95, 0., 0.], [.95, 2., 0.], [.95, 0., 1.]]])
        blocked = np.column_stack((np.ones(300), np.ones(300), np.linspace(.49, .51, 300)))
        xyz = np.vstack((blocked, [.8, 1., 1.]))
        stats = {}
        self.assertTrue(self.bind_surface(xyz, nodes, walls=wall, stats=stats))
        np.testing.assert_allclose(stats['contact_xyz'], [.8, 1., 1.], atol=2e-5)

    def test_reference_range_is_not_promoted_to_a_near_binding(self):
        xyz = np.array([[1., 1., .5]])
        nodes = {'reference': dict(position=[3., 0., .5], floor=0, adjacent=['e'])}
        target, = self.bind_surface(xyz, nodes)
        self.assertEqual(target['approach_quality'], 'nearest')
        self.assertEqual(target['approach_range_m'], 2.)
        nodes['reference']['position'][0] = 5.
        target, = self.bind_surface(xyz, nodes)
        self.assertEqual(target['approach_quality'], 'nearest')
        self.assertEqual(target['approach_range_m'], 4.)

    def test_overlapping_floor_nodes_are_checked_before_primary_selection(self):
        xyz = np.array([[1., 1.8, .5]])
        nodes = {'wrong': dict(position=[1., 3., .5], floor=1, adjacent=['e']),
                 'correct': dict(position=[1.5, 0., .5], floor=0, adjacent=['e'])}
        stats = {}
        targets = self.bind_surface(xyz, nodes, stats=stats)
        self.assertEqual([t['node'] for t in targets], ['correct'])
        self.assertEqual(stats['rejections']['wrong'], 'floor_separated')
        self.assertEqual(stats['floor_y'], 0.)

    def test_upper_rug_rejects_lower_floor_despite_zero_horizontal_gap(self):
        xyz = np.array([[1., 3.02, .5]])
        nodes = {'lower': dict(position=[1., 0., .5], floor=0, adjacent=['e']),
                 'upper': dict(position=[1.5, 3., .5], floor=1, adjacent=['e'])}
        stats = {}
        targets = self.bind_surface(xyz, nodes, stats=stats)
        self.assertEqual([t['node'] for t in targets], ['upper'])
        self.assertEqual(stats['rejections']['lower'], 'floor_separated')

    def test_hanging_landmark_allows_multiple_stair_heights(self):
        xyz = np.array([[.5, 2., .4], [1.1, 2., .4], [1.1, 2., 1.1], [.5, 2., 1.1]])
        nodes = {str(i): dict(position=[.55+i*.2, y, .5], floor=0, adjacent=['e'])
                 for i, y in enumerate((0., .65, 1.))}
        nav = np.ones((30, 20), dtype=bool)
        heights = np.repeat(np.clip((np.arange(30)*.1-.55)*2.5, 0., 1.)[:, None], 20, axis=1)
        floor = Floor(0, 50., .1, (0, 0), nav.copy(), np.zeros_like(nav), nav.astype(float),
                      nav.copy(), heights=heights)
        targets = self.bind_surface(xyz, nodes, floors=[floor])
        self.assertEqual({t['node'] for t in targets}, set(nodes))

    def test_missing_instance_surface_does_not_use_the_box_or_room(self):
        nodes = {'here': dict(position=[1., 0., .5], floor=0, adjacent=['e'])}
        nav = np.ones((20, 20), dtype=bool)
        floor = Floor(0, 0., .1, (0, 0), nav, ~nav, nav.astype(float), nav)
        stats = {}
        self.assertFalse(object_targets(dict(center=np.array([1., 1., .5])), None,
                                        nodes, nodes, [floor], walls=WallIndex([]), stats=stats))
        self.assertTrue(stats['missing_surface'])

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

    def test_hanging_height_does_not_guess_a_room_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'fixture.house'
            p.write_text(HOUSE)
            house = self.fixture_house(p)
        obj = house['objects'][0]
        original = {k: obj[k].copy() for k in ('center', 'lo', 'hi')}
        for shift, expected in ((0., True), (1.8, True), (4., True), (-4., False)):
            for k in original:
                obj[k] = original[k] + [0., shift, 0.]
            write_mesh(house['wall_mesh'], house)
            data, audit = convert(house, FlatPathfinder(), 'mp3d/fixture/fixture.glb')
            self.assertEqual('s00000' in data['semantic']['entities'], expected)
            if not expected:
                self.assertEqual(audit['approach_stages']['s00000']['result'], 'floor_separated')
                self.assertIn('s00000', data['context_landmarks'])

    def test_final_landing_height_follows_reselected_primary_on_a_slope(self):
        class SlopePathfinder(FlatPathfinder):
            def build_navmesh_vertices(self, island):
                return [[0, 0, 0], [2, 1, 0], [2, 1.6, 2], [0, .6, 2]]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fixture.house'
            path.write_text(HOUSE.replace('O 0 0 0 1 -1', 'O 0 0 0 .45 -1')
                            + 'O 1 0 0 .55 -1 .5 1 0 0 0 1 0 .2 .2 .5 0 0 0 0 0 0 0 0\n')
            data, audit = convert(self.fixture_house(path), SlopePathfinder(), 'mp3d/fixture/fixture.glb')
        moved = audit['approach_stages']['s00001']
        self.assertNotEqual(moved['seed'], moved['node'])
        nodes = data['geometry']['nodes']
        self.assertGreater(abs(nodes[moved['seed']]['position'][1]-nodes[moved['node']]['position'][1]), .01)
        for eid, obj in data['semantic']['entities'].items():
            stage = audit['approach_stages'][eid]
            self.assertEqual(stage['floor_y'], nodes[obj['anchor']]['position'][1])
            self.assertEqual(stage['node_y'], stage['floor_y'])

    def test_same_name_instances_preserve_their_last_landing(self):
        from cognitive_vln.semantic.compact_map import compact_navigation_map
        from cognitive_vln.semantic.navigation_protocol import NAVIGATION_POLICIES
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.house"
            base = HOUSE.replace("O 0 0 0 1 -1", "O 0 0 0 .45 -1")
            for x in (".45", ".55"):
                p.write_text(base + f"O 1 0 0 {x} -1 .5 1 0 0 0 1 0 .2 .2 .5 0 0 0 0 0 0 0 0\n")
                data, audit = convert(self.fixture_house(p), FlatPathfinder(), "mp3d/fixture/fixture.glb")
                self.assertEqual(data, compact_navigation_map(data))
                self.assertTrue(NAVIGATION_POLICIES.items() <= data["source"].items())
                sem = data["semantic"]
                self.assertEqual(set(sem["entities"]) | set(data["context_landmarks"]), {"s00000", "s00001"})
                self.assertEqual(set(sem["regions"]["mp3d_r0_f0"]["entities"]), set(sem["entities"]))
                used = set()
                for eid, obj in sem["entities"].items():
                    stops = [t["node"] for t in obj["targets"]]
                    self.assertTrue(stops)
                    used.update(stops)
                    self.assertEqual(stops[0], obj["anchor"])
                    for n in stops:
                        self.assertIn(eid, data["geometry"]["nodes"][n]["entities"])
                if x == ".45":
                    self.assertEqual(audit["approach_outcomes"], {"kept": 2})
                    self.assertEqual(len(data["context_landmarks"]), 0)
                    self.assertGreaterEqual(len(used), 1)

    def test_wrong_room_label_does_not_change_geometric_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fixture.house'
            path.write_text(HOUSE)
            house = self.fixture_house(path)
        first, _ = convert(house, FlatPathfinder(), 'mp3d/fixture/fixture.glb')
        house['objects'][0]['region'] = 123456
        second, audit = convert(house, FlatPathfinder(), 'mp3d/fixture/fixture.glb')
        self.assertEqual(first['semantic']['entities']['s00000']['targets'],
                         second['semantic']['entities']['s00000']['targets'])
        self.assertEqual(audit['approach_stages']['s00000']['annotated_room'], 123456)
        self.assertEqual(audit['approach_stages']['s00000']['landing_room'], 0)
        self.assertEqual(first['geometry'], second['geometry'])

    def test_occupied_landing_is_rejected_without_requiring_free_contact_cells(self):
        nav = np.ones((30, 20), dtype=bool)
        floor = Floor(0, 0., .1, (0, 0), nav.copy(), np.zeros_like(nav), nav.astype(float), nav.copy())
        nodes = {'here': dict(position=[.5, 0., .5], floor=0, adjacent=['e'])}
        xyz = np.array([[1., 1., .5]])
        floor.free[7, :] = False
        self.assertTrue(self.bind_surface(xyz, nodes, floors=[floor]))
        floor.occupied[floor.index(nodes['here']['position'])] = True
        self.assertFalse(self.bind_surface(xyz, nodes, floors=[floor]))

    def test_batched_wall_contacts_match_scalar_wall_index(self):
        rng = np.random.default_rng(20261231)
        faces = rng.uniform(-4., 4., (80, 3, 3))
        faces[:40, :, 0] = faces[:40, :1, 0]
        faces[40:, :, 2] = faces[40:, :1, 2]
        walls = WallIndex(faces)
        for point in rng.uniform(-3., 3., (8, 3)):
            contacts = rng.uniform(-5., 5., (260, 2))
            contacts[0] = point[::2]
            contacts[1] = point[::2] + 1e-8
            expected = [not walls.crosses(point, contact) for contact in contacts]
            np.testing.assert_array_equal(wall_clear_contacts(point, contacts, walls), expected)
            origins = np.tile(point, (len(contacts), 1))
            np.testing.assert_array_equal(wall_clear_contacts(origins, contacts, walls), expected)
        np.testing.assert_array_equal(wall_clear_contacts(point, contacts, WallIndex([])), True)
        self.assertEqual(len(wall_clear_contacts(point, np.empty((0, 2)), walls)), 0)

    def test_wall_face_chunks_preserve_clear_contacts_and_open_endpoints(self):
        faces = np.array([[[x, 0., -2.], [x, 2., -2.], [x, 0., 2.]]
                          for x in np.linspace(0., 2., 1024)])
        walls = WallIndex(faces)
        point = np.array([-.5, 0., 0.])
        contacts = np.tile([[2.5, 0.], [-1., 0.], [-.1, 0.], [0., 0.], [-.5, 0.]], (60, 1))
        expected = [not walls.crosses(point, contact) for contact in contacts]
        np.testing.assert_array_equal(wall_clear_contacts(point, contacts, walls), expected)


    def test_no_glb_or_front_face_is_required(self):
        nav = np.ones((30, 30), dtype=bool)
        floor = Floor(0, 0., .1, (0, 0), nav, np.zeros_like(nav), nav.astype(float), nav.copy())
        nodes = {'here': dict(position=[.5, 0., 1.], floor=0, adjacent=['e'])}
        triangle = np.array([[[1., .5, .8], [1., 1.5, .8], [1., 1., 1.2]]])
        results = []
        for winding in (triangle, triangle[:, ::-1]):
            path = Path(self.mesh_root.name)/'winding_semantic.ply'
            write_triangles(path, winding, [0])
            xyz = dict(instance_surfaces(path, {0}))[0]
            stats = {}
            results.append(object_targets(dict(center=xyz.mean(axis=0)), xyz, nodes, nodes,
                                          [floor], walls=WallIndex([]), stats=stats))
            self.assertFalse(stats['visual_visibility_verified'])
            self.assertNotIn('physical_face', stats)
            self.assertFalse(path.with_suffix('.glb').exists())
        self.assertTrue(results[0])
        self.assertEqual(results[0], results[1])

    def test_rug_below_navmesh_retains_original_layer_tolerance(self):
        nodes = {'lower': dict(position=[1., 0., .5], floor=0, adjacent=['e']),
                 'upper': dict(position=[1.5, 3.1, .5], floor=1, adjacent=['e'])}
        targets = self.bind_surface([[1., 2.9, .5]], nodes)
        self.assertEqual([t['node'] for t in targets], ['upper'])

    def test_cached_ground_and_equal_height_components(self):
        nav = np.ones((30, 30), dtype=bool)
        floors = [Floor(i, 50., .1, (0, 0), nav.copy(), np.zeros_like(nav), nav.astype(float),
                        nav.copy(), heights=np.zeros(nav.shape)) for i in (0, 1)]
        nodes = {str(i): dict(position=[.5+i*.1, 0., .5], floor=i, adjacent=['e']) for i in (0, 1)}
        first, second = {}, {}
        xyz = [[1., 1., .5]]
        a = self.bind_surface(xyz, nodes, floors=floors, stats=first)
        b = self.bind_surface(xyz, nodes, floors=floors, stats=second,
                              ground=GroundSurface(floors))
        self.assertEqual(a, b)
        self.assertEqual(first, second)
        self.assertEqual({t['node'] for t in a}, set(nodes))

    def test_unsafe_or_empty_nodes_do_not_index_empty_ground(self):
        nodes = {'here': dict(position=[20., 0., .5], floor=0, adjacent=['e'])}
        self.assertFalse(self.bind_surface([[1., 1., .5]], nodes))
        self.assertFalse(self.bind_surface([[1., 1., .5]], {}))

    def test_platform_edge_missing_direct_column_rejects_lower_floor(self):
        nav = np.ones((30, 20), dtype=bool)
        upper = nav.copy()
        upper[:13] = False
        floors = [Floor(0, 0., .1, (0, 0), nav.copy(), np.zeros_like(nav), nav.astype(float), nav.copy()),
                  Floor(1, 3., .1, (0, 0), upper.copy(), np.zeros_like(nav), upper.astype(float), upper)]
        nodes = {'lower': dict(position=[1., 0., .5], floor=0, adjacent=['e']),
                 'upper': dict(position=[1.4, 3., .5], floor=1, adjacent=['e'])}
        stats = {}
        targets = self.bind_surface([[1., 3.3, .4], [1.6, 3.3, .4], [1.6, 3.3, .8]],
                                    nodes, floors=floors, stats=stats)
        self.assertEqual([t['node'] for t in targets], ['upper'])
        self.assertEqual(stats['rejections']['lower'], 'floor_separated')

    def test_lower_candidate_cannot_certify_itself_under_an_upper_navmesh_hole(self):
        nav = np.ones((50, 30), dtype=bool)
        upper = nav.copy()
        upper[:24] = False
        floors = [Floor(i, y, .1, (0, 0), mask, ~mask, mask.astype(float), mask.copy())
                  for i, (y, mask) in enumerate(((0., nav), (3., upper)))]
        nodes = {'below': dict(position=[1., 0., 1.], floor=0, adjacent=['e']),
                 'above': dict(position=[2.55, 3., 1.], floor=1, adjacent=['e'])}
        xyz = [[1., 3.1, 1.]]
        for names in (['below'], ['above', 'below'], ['below', 'above']):
            stats = {}
            chosen = self.bind_surface(xyz, {n: nodes[n] for n in names}, floors=floors, stats=stats)
            self.assertEqual(stats['support_y'], 3.)
            self.assertEqual(stats['rejections']['below'], 'floor_separated')
            self.assertEqual([t['node'] for t in chosen], ['above'] if 'above' in names else [])

    def test_ground_search_keeps_looking_on_same_storey_through_a_door(self):
        # Directly under the object is another storey. The nearest upper
        # sample is behind a wall. The door opening is farther than 1.10 m.
        nav = np.ones((40, 30), dtype=bool)
        upper = np.zeros_like(nav)
        upper[17:20, 9:11] = True
        upper[9:11, 24:26] = True
        floors = [Floor(i, y, .1, (0, 0), mask, ~mask, mask.astype(float), mask.copy())
                  for i, (y, mask) in enumerate(((0., nav), (3., upper)))]
        nodes = {'below': dict(position=[1., 0., 1.], floor=0, adjacent=['e']),
                 'behind': dict(position=[1.8, 3., 1.], floor=1, adjacent=['e']),
                 'door': dict(position=[1., 3., 2.5], floor=1, adjacent=['e'])}
        walls = WallIndex([[[1.4, 3., .5], [1.4, 5., .5], [1.4, 3., 1.5]]])
        stats = {}
        chosen = self.bind_surface([[1., 2.8, 1.]], nodes, walls=walls, floors=floors, stats=stats)
        self.assertEqual([t['node'] for t in chosen], ['door'])
        self.assertEqual(stats['rejections'], {'below': 'floor_separated', 'behind': 'wall_separated'})

    def test_hanging_object_above_lower_floor_next_to_stairs_behind_wall(self):
        nav = np.ones((40, 30), dtype=bool)
        stair = nav.copy()
        stair[:16] = False
        floors = [Floor(i, y, .1, (0, 0), mask, ~mask, mask.astype(float), mask.copy())
                  for i, (y, mask) in enumerate(((0., nav), (2., stair)))]
        wall = WallIndex([[[1.4, 2., -1.], [1.4, 4., -1.], [1.4, 2., 5.]]])
        nodes = {'ground': dict(position=[1., 0., 1.], floor=0, adjacent=['e']),
                 'tread': dict(position=[1.8, 2., 1.], floor=1, adjacent=['e'])}
        chosen = self.bind_surface([[1., 2.2, 1.]], nodes, floors=floors, walls=wall)
        self.assertEqual([t['node'] for t in chosen], ['ground'])

    def test_export_expands_beyond_the_preferred_search_radius(self):
        from cognitive_vln.semantic.official_training_map import build_entities
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'fixture.house'
            p.write_text(HOUSE)
            house = self.fixture_house(p)
        nav = np.ones((70, 30), dtype=bool)
        floor = Floor(0, 0., .1, (0, 0), nav, ~nav, nav.astype(float), nav.copy())
        nodes = {'far': dict(position=[5., 0., 1.], floor=0, adjacent=['e'], entities=[], regions=['r'])}
        regions = {'r': dict(official_room_id=123, entities=[])}
        entities, _, stages = build_entities(house, regions, nodes, [floor])
        self.assertTrue(stages['s00000']['expanded'])
        self.assertGreater(stages['s00000']['gap_m'], 3.)
        self.assertEqual(entities['s00000']['anchor'], 'far')
        self.assertEqual(nodes['far']['entities'], ['s00000'])

    def test_large_object_retains_distinct_directions_across_an_open_boundary(self):
        from cognitive_vln.semantic.compact_map import _select_node_landmarks
        nodes = {n: dict(position=[x, y, 1.], floor=int(y == 3.), adjacent=['e'], regions=[room])
                 for n, x, y, room in (('left', 1.95, 0., 'a'), ('far_left', 1.65, 0., 'a'),
                                       ('right', 6.05, 0., 'b'), ('upstairs', 6.15, 3., 'c'))}
        targets = self.bind_surface([[2.5, .5, 1.], [5.5, .5, 1.]], nodes)
        self.assertEqual({t['node'] for t in targets}, {'left', 'far_left', 'right'})
        obj = dict(official_object_id=0, position=[4., .5, 1.], region='a', status='confirmed',
                   anchor='left', category='bed', targets=targets)
        _select_node_landmarks({'bed': obj}, {}, {}, nodes)
        self.assertEqual({t['node'] for t in obj['targets']}, {'left', 'right'})
        wall = WallIndex([[[5.8, 0., 0.], [5.8, 2., 0.], [5.8, 2., 2.]]])
        targets = self.bind_surface([[2.5, .5, 1.], [5.5, .5, 1.]], nodes, walls=wall)
        self.assertEqual({t['node'] for t in targets}, {'left', 'far_left'})

    def test_stair_base_below_map_uses_real_lowest_landing_surface_only(self):
        floor = np.ones((40, 20), dtype=bool)
        floors = [Floor(i, y, .1, (0, 0), floor, ~floor, floor.astype(float), floor.copy())
                  for i, y in enumerate((0., 3.))]
        nodes = {'bottom': dict(position=[.5, 0., .5], floor=0, adjacent=['e']),
                 'top': dict(position=[.5, 3., .5], floor=1, adjacent=['e'])}
        xyz = np.array([[.5, -1.5, .5], [.9, .1, .5], [.5, 3., .5]])
        stats = {}
        targets = object_targets(dict(center=xyz.mean(axis=0)), xyz, nodes, nodes, floors,
                                 walls=WallIndex([]), stats=stats)
        self.assertEqual([t['node'] for t in targets], ['bottom'])
        self.assertEqual(stats['vertex'], 1)
        self.assertEqual(stats['contact_xyz'], xyz[1].tolist())
        self.assertEqual(stats['gap_m'], .4)
        wall = WallIndex([[[.7, 0., 0.], [.7, 2., 0.], [.7, 0., 1.]]])
        self.assertFalse(self.bind_surface(xyz, nodes, floors=floors, walls=wall))
        self.assertFalse(self.bind_surface(xyz[[0, 2]], nodes, floors=floors))
