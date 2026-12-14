"""Active-area passage discovery, safety invalidation and local-floor ambiguity."""
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt

from cognitive_vln.mapping.coverage import assess, geometry_completion_reasons
from cognitive_vln.mapping.frontier import FrontierHistory
from cognitive_vln.mapping.geometry import Floor, Fusion
from cognitive_vln.mapping.multilevel import (PASSAGE, elevation_passages, connected_local_step,
                                         _row)
from test_multilevel_exploration import cloud


class IncrementalPassages(unittest.TestCase):
    def setUp(self):
        self.fusion=Fusion(.1,.1,0)
        self.start=[.05,0,2.95]
        self.fusion.observe_points(cloud(),[0,.6,0],self.start,raycast=False)
        self.fusion.visit(self.start)

    def floors(self):
        result,_,_=assess(self.fusion.finalize(),self.start,
                          {"robot_clearance_m":.1},search_elevation=False)
        return result

    def compare(self,floors,previous=()):
        actual=elevation_passages(self.fusion,floors,previous)
        stats=deepcopy(self.fusion._passage_index.last_stats)
        expected=elevation_passages(self.fusion,floors,previous,incremental=False)
        self.assertEqual(actual,expected)
        return actual,stats

    def test_unchanged_map_never_repeats_swept_step(self):
        floors=self.floors()
        first,_=self.compare(floors)
        self.assertTrue(first)
        with patch.object(self.fusion.elevation,"step",side_effect=AssertionError("repeat sweep")):
            again=elevation_passages(self.fusion,floors,first)
        self.assertEqual(first,again)
        self.assertEqual(self.fusion._passage_index.last_stats["searched_origins"],0)

    def test_local_returns_collision_and_raster_changes_match_full_scan(self):
        floors=self.floors()
        first,_=self.compare(floors)
        # Remote return does not invalidate the origin tiles.
        self.fusion.elevation.observe([[80.,0.,80.]])
        _,stats=self.compare(floors,first)
        self.assertEqual(stats["searched_origins"],0)
        # Add a blocking body return on a previously supported tread.
        r=first[0]
        foot=np.asarray(r["frontier_position"])
        self.fusion.elevation.observe([foot+[0,.30,0]])
        current,stats=self.compare(floors,first)
        self.assertGreater(stats["searched_origins"],0)
        self.fusion.floor(foot[1])["collision"].add(self.fusion.elevation.key(foot))
        current,_=self.compare(floors,current)
        # Connected raster may shrink, then grow again even without new returns.
        saved=[f.nav.copy() for f in floors]
        for f in floors:
            f.nav[:]=False
            f.walk[:]=False
        _,_=self.compare(floors,current)
        for f,nav in zip(floors,saved):
            f.nav[:]=nav
        self.compare(floors,current)

    def test_height_journal_survives_independent_cold_reference(self):
        floors=self.floors()
        first,_=self.compare(floors)
        self.assertFalse(self.fusion.elevation._changed_columns)
        # A distant observation should update the height index without
        # reconsidering any previously connected local origin.
        self.fusion.elevation.observe([[80.,0.,80.]])
        expected=elevation_passages(self.fusion,floors,first,incremental=False)
        self.assertTrue(self.fusion.elevation._changed_columns)
        actual=elevation_passages(self.fusion,floors,first)
        self.assertEqual(actual,expected)
        stats=self.fusion._passage_index.last_stats
        self.assertEqual(stats["height_columns_examined"],1)
        self.assertEqual(stats["searched_origins"],0)
        self.assertFalse(self.fusion.elevation._changed_columns)
        self.fusion.elevation.columns[(801,801)].add(4)
        self.assertEqual(self.fusion.elevation._changed_columns,{(801,801)})
        self.compare(floors,actual)

    def test_new_stairs_are_discovered_after_flat_scan(self):
        fusion=Fusion(.1,.1,0)
        points=cloud()
        flat=points[points[:,2]>=0]
        fusion.observe_points(flat,[0,.6,0],self.start,raycast=False)
        fusion.visit(self.start)
        self.fusion=fusion
        before,_=self.compare(self.floors())
        self.assertEqual(before,[])
        fusion.observe_points(points[points[:,2]<0],[0,.6,0],self.start,raycast=False)
        after,_=self.compare(self.floors(),before)
        self.assertTrue(any(len(r["elevation_path"])>=3 for r in after))

    def test_new_landing_evidence_invalidates_remote_candidate_cache(self):
        points=cloud(lambda z:.15 if z<0 else 0.)
        flat=points[points[:,2]>=0]
        short=points[(points[:,2]<0)&(points[:,2]>=-.3)]
        f=Fusion(.1,.1,0)
        f.observe_points(np.vstack([flat,short]),[0,.6,0],self.start,raycast=False)
        f.visit(self.start)
        self.fusion=f
        before,_=self.compare(self.floors())
        self.assertEqual(before,[])
        f.observe_points(points[points[:,2]<-.3],[0,.6,0],self.start,raycast=False)
        after,stats=self.compare(self.floors(),before)
        self.assertTrue(after)
        self.assertGreater(stats["searched_origins"],0)

    def test_small_step_in_existing_ground_not_new_entrance(self):
        mask=np.ones((30,30),bool)
        f=Floor(0,.072447,.1,[-15,-15],mask,~mask,
                distance_transform_edt(mask)*.1,mask.copy(),
                heights=np.full(mask.shape,.072447))
        a=[.05,.072447,.15]; b=[.30,-.025,.15]
        self.assertTrue(connected_local_step([f],[a,b]))
        # Preserve a real shallow threshold into unseen space.
        f.free[f.index(b)]=False
        f.nav[f.index(b)]=False
        self.assertFalse(connected_local_step([f],[a,b]))
        f.free[f.index(b)]=True
        f.nav[f.index(b)]=True
        self.assertFalse(connected_local_step([f],[a,b,[.55,-.175,.15]]))

    def test_noise_does_not_reopen_previous_supported_path(self):
        f=self.floors()[0]
        path=[[.05,0,.15],[.05,.15,-.10]]
        r=_row(self.fusion,f,path)
        history=FrontierHistory(max_no_gain_attempts=1)
        row=history.update([r])[0]
        history.record(row["id"],"f0",path[0],0,"view_inspected")
        self.fusion.elevation.observe([[.3,.6,.3]])
        row=history.update([_row(self.fusion,f,path)])[0]
        self.assertTrue(row["exploration_suspended"])
        # A new supported monotone tread must reopen a paused single step.
        row=history.update([_row(self.fusion,f,[*path,[.05,.30,-.35]])])[0]
        self.assertFalse(row["exploration_suspended"])

    def test_repair_preview_cannot_claim_elevation_completion(self):
        with patch("cognitive_vln.mapping.coverage.elevation_passages",
                   side_effect=AssertionError("repair used elevation search")):
            _,audit,_=assess(self.fusion.finalize(),self.start,
                {"robot_clearance_m":.1},fusion=self.fusion,search_elevation=False)
        self.assertIn("elevation search deferred",geometry_completion_reasons(audit))
        self.assertFalse(audit["multilevel"]["all_connected_levels_observed_frontiers_resolved"])


if __name__=="__main__":
    unittest.main()
