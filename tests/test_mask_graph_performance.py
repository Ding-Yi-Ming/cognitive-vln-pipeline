"""Exactness tests for the mask-graph acceleration (no GPU needed)."""
import random
import unittest
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from cognitive_vln.pipeline.mask_graph_fusion import (
    _Node, _edges, _hash_neighbors, _incidence, _observer_schedule,
    _pair_consensus, _refresh_edges, _index,
)
from cognitive_vln.pipeline.surface_voxels import GRAPH_VOXEL_M, voxel_centers


def packed(x, y, z):
    return (x << 42) | (y << 21) | z


def explicit_edges(nodes, frames, threshold=.90, min_obs=1):
    edges = []
    for i, j in combinations(sorted(nodes), 2):
        n, support, _ = _pair_consensus(nodes[i], nodes[j], frames)
        if n >= min_obs and support/n >= threshold:
            edges.append((n, support, i, j))
    return sorted(edges, key=lambda e: (-e[0], -e[1], e[2], e[3]))


class MaskGraphPerformanceTests(unittest.TestCase):
    def test_hash_neighbors_equivalent_to_metric_query_including_field_boundaries(self):
        rng = random.Random(7)
        limit = (1 << 21)-1
        keys = {packed(x,y,z) for corner in (0, 100, limit-4)
                for x in range(corner, corner+5)
                for y in range(corner, corner+5)
                for z in range(corner, corner+5)
                if rng.random() > .30}
        # Adjacent encoded integers may represent different axes at a boundary.
        keys.update([packed(100, 100, limit), packed(100, 101, 0),
                     packed(100, limit, 100), packed(101, 0, 100)])
        ordered = sorted(keys)
        xyz = voxel_centers(ordered, GRAPH_VOXEL_M)
        metric = cKDTree(xyz).query_ball_point(xyz, .03000001)
        actual = _hash_neighbors(keys)
        self.assertEqual({k: set(v) for k,v in actual.items()},
                         {k: {ordered[i] for i in v} for k,v in zip(ordered, metric)})
        points = [set(ordered[::3]), set(ordered[1::3]), set(ordered[2::3])]
        observed, owners = _index(points, [0,0,1], GRAPH_VOXEL_M)
        expanded = [set().union(*(actual[c] for c in p)) for p in points]
        self.assertEqual(observed, expanded)
        for cell in set().union(*expanded):
            expected = []
            shared = [i for i in (0,1) if cell in expanded[i]]
            if len(shared) == 1:
                expected.append((0,shared[0]))
            if cell in expanded[2]:
                expected.append((1,2))
            self.assertEqual(set(owners[cell]),set(expected))

    def test_weighted_schedule_matches_original_percentiles(self):
        rng = random.Random(17)
        for size in [0,1,2,5,25,60,150]:
            for _ in range(8):
                choices = [{v for v in range(30) if rng.random()<.25} for _ in range(10)]
                visible = [set(rng.choice(choices)) for _ in range(size)]
                incidence = _incidence(visible,30)
                positive = (incidence @ incidence.T).data
                expected = (sorted({max(1,int(x)) for x in np.percentile(
                    positive, list(range(95,-1,-5)))},reverse=True) if len(positive) else [])
                self.assertEqual(_observer_schedule(visible,30),expected)

    def test_signature_edges_and_incremental_refresh_match_full_graph(self):
        rng = random.Random(37)
        for _ in range(12):
            frames = [i//2 for i in range(36)]
            signatures = []
            for _ in range(8):
                seen = {f for f in range(18) if rng.random() < .45}
                supported = {m for m in range(36) if frames[m] in seen and rng.random()<.85}
                signatures.append((seen,supported))
            nodes={}
            for i in range(45):
                seen,supported=rng.choice(signatures)
                nodes[i]=_Node({i},set(seen),set(supported))
            edges=_edges(nodes,frames,.90,1)
            self.assertEqual(edges,explicit_edges(nodes,frames))
            for min_obs in [1,2,5,10]:
                self.assertEqual(_edges(nodes,frames,.90,min_obs),
                                 explicit_edges(nodes,frames,min_obs=min_obs))
            for _ in range(7):
                a,b=rng.sample(list(nodes),2)
                left,right=nodes[a],nodes[b]
                nodes[a]=_Node(left.members|right.members,left.visible|right.visible,
                               left.contained|right.contained)
                del nodes[b]
                edges=_refresh_edges(edges,nodes,{a},frames)
                self.assertEqual(edges,explicit_edges(nodes,frames))

if __name__ == "__main__":
    unittest.main()
