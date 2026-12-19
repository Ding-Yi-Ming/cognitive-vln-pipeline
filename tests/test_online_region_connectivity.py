import unittest

import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.semantic.global_regions import _online_partition
from cognitive_vln.semantic.region_refine import connected, partition


def grid(width, height):
    nav = np.ones((width, height), dtype=bool)
    floor = Floor(0, 0., .5, (0, 0), nav, ~nav, np.full(nav.shape, .5), nav)
    return floor, {"cells": [(x, y) for x in range(width) for y in range(height)], "nodes": []}


class OnlineConnectivity(unittest.TestCase):
    def test_keep_camera_cells_and_strict_offline_validation(self):
        floor, scope = grid(11, 5)
        seeds = [{(0, 2), (10, 2)}, {(5, 0)}]
        original = [s.copy() for s in seeds]
        with self.assertRaisesRegex(ValueError, "connected"):
            partition(floor, scope, seeds, clearance_bias=0.)
        groups, owners, repairs = _online_partition(floor, scope, seeds, {}, {})
        self.assertEqual(original, seeds)
        self.assertEqual(set(owners), set(scope["cells"]))
        self.assertTrue(all(s <= g and connected(floor, g) for s, g in zip(seeds, groups)))
        self.assertTrue(repairs)

    def test_foreign_seed_blocks_only_route(self):
        floor, scope = grid(7, 1)
        with self.assertRaisesRegex(ValueError, "no verified path"):
            _online_partition(floor, scope, [{(0, 0), (6, 0)}, {(3, 0)}], {}, {})

    def test_sparse_station_bridge(self):
        floor, scope = grid(7, 4)
        nodes = {n: {"cell": p, "adjacent": []} for n, p in
                 zip("abcde", [(1, 1), (5, 1), (2, 2), (3, 3), (4, 3)])}
        scope["nodes"] = list(nodes)
        edges = {}
        for u, v in ("ac", "ca", "bc", "cb", "cd", "dc", "de", "ed"):
            nodes[u]["adjacent"].append(u + v)
            edges[u + v] = {"to": v}
        seeds = [{(3, 0)}, {(3, 3)}]
        groups, owners, repairs = _online_partition(floor, scope, seeds, nodes, edges)
        self.assertEqual([owners[n["cell"]] for n in nodes.values()], [0, 0, 0, 1, 1])
        self.assertTrue(all(connected(floor, g) for g in groups))
        self.assertEqual(len(repairs), 1)
