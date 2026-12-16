import gzip
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.official_training_map import (
    habitat_xyz, read_house, room_at, raster_navmesh, verified_cell_links,
    connected_parts, make_floors, object_targets, training_scenes, convert, main,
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

    def test_no_validation_split(self):
        with self.assertRaises(ValueError):
            training_scenes("val_unseen/val_unseen.json.gz")
