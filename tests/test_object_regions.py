"""Object ownership follows measured XYZ, never the observer room."""
import unittest

import numpy as np

from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3.object_regions import ObjectRegionIndex, bind_object_regions, record_region_review


def fixture():
    # Two rooms with occupied furniture/partition cells in between.
    nav = np.zeros((24, 10), dtype=bool)
    nav[:10, :] = True
    nav[14:, :] = True
    nav[17:20, 3:7] = False  # furniture in bathroom
    floor = Floor(0, 0., .1, (0, 0), nav.copy(), ~nav,
                  np.ones_like(nav, dtype=float), nav)
    regions = {
        "dining": {"floor": 0, "cells": [list(p) for p in np.argwhere(nav) if p[0] < 10]},
        "bathroom": {"floor": 0, "cells": [list(p) for p in np.argwhere(nav) if p[0] >= 14]},
    }
    return floor, regions


class ObjectRegionTests(unittest.TestCase):
    def test_direct_cell_even_if_visible_from_other_room(self):
        f, regions = fixture()
        row = {"position": [1.55, .8, .55], "region": "dining",
               "targets": [{"node": "dining_view"}], "views": [{"node": "dining_view"}]}
        before = row["targets"][:], row["views"][:]
        ObjectRegionIndex(regions, [f]).bind(row)
        self.assertEqual(row["region"], "bathroom")
        self.assertEqual(row["region_binding"]["method"], "position_cell")
        self.assertEqual((row["targets"], row["views"]), before)

    def test_furniture_footprint_uses_nearby_region_cells(self):
        f, regions = fixture()
        region, audit = ObjectRegionIndex(regions, [f]).locate([1.85, .6, .55])
        self.assertEqual(region, "bathroom")
        self.assertEqual(audit["method"], "nearby_region_cell")

    def test_boundary_does_not_guess_from_camera_or_class(self):
        f, regions = fixture()
        region, audit = ObjectRegionIndex(regions, [f]).locate([1.2, .7, .55])
        self.assertIsNone(region)
        self.assertEqual(audit["method"], "ambiguous")
        self.assertEqual({c["region"] for c in audit["candidates"]}, {"bathroom", "dining"})

    def test_close_direct_hit_also_requires_gpt(self):
        f, regions = fixture()
        # Adjacent traversable partitions, with the object 2cm inside dining.
        regions["bathroom"]["cells"] += [[10,z] for z in range(10)]
        f.nav[10,:] = True
        region,audit = ObjectRegionIndex(regions,[f]).locate([.98,.6,.55])
        self.assertIsNone(region)
        self.assertEqual(audit["method"],"ambiguous")
        self.assertEqual(audit["review_candidates"][0]["region"],"dining")
        self.assertAlmostEqual(audit["review_candidates"][1]["distance_m"],.02)

    def test_gpt_region_persists_only_for_current_candidates(self):
        f, regions = fixture()
        index=ObjectRegionIndex(regions,[f])
        obj={"position":[1.2,.7,.55],"evidence_refs":["f:front"]}
        index.bind(obj)
        with self.assertRaises(ValueError):
            record_region_review(obj,{"region_id":"fake","evidence_refs":["f:front"]})
        with self.assertRaises(ValueError):
            record_region_review(obj,{"region_id":"dining","evidence_refs":["other:front"]})
        record_region_review(obj,{"region_id":"dining","evidence_refs":["f:front"]})
        self.assertEqual(index.bind(obj),"dining")
        self.assertEqual(obj["region_binding"]["method"],"gpt_boundary_review")
        obj["position"]=[1.21,.7,.55]
        self.assertIsNone(index.bind(obj))

    def test_strict_final_map_excludes_but_audits_unresolved(self):
        f,regions=fixture()
        rows={"near":{"category":"chair","position":[1.2,.7,.55]},
              "far":{"category":"bed","position":[100,.7,100]},
              "good":{"category":"chair","position":[.5,.7,.5]}}
        data={"source":{},"semantic":{"regions":regions,"entities":rows}}
        bind_object_regions(data,[f],require_bound=True)
        self.assertEqual(set(rows),{"good"})
        audit=data["semantic_observation_audit"]["object_region_binding"]
        self.assertEqual(audit["unbound_retained"],0)
        self.assertEqual(audit["excluded_count"],2)
        self.assertEqual(audit["excluded_entities"]["near"]["reason"],"ambiguous")
        bind_object_regions(data,[f],require_bound=True)
        self.assertEqual(data["semantic_observation_audit"]["object_region_binding"]["excluded_count"],2)

    def test_unlocalized_and_distant_objects_remain_searchable_without_region(self):
        f, regions = fixture()
        index = ObjectRegionIndex(regions, [f])
        for p, method in [(None, "no_position"), ([100., .5, 100.], "no_region_support")]:
            row = {"category": "toilet", "position": p, "region": "dining",
                   "targets": [{"node": "some_view"}]}
            index.bind(row)
            self.assertIsNone(row["region"])
            self.assertEqual(row["region_binding"]["method"], method)
            self.assertTrue(row["targets"])

    def test_overlapping_storeys_use_object_height_not_observer_floor(self):
        f, regions = fixture()
        top = Floor(9, 2.8, f.cell, f.origin, f.free, f.occupied, f.clearance, f.nav)
        regions["upper"] = {"floor": 9, "cells": regions["bathroom"]["cells"]}
        index = ObjectRegionIndex(regions, [f, top])
        self.assertEqual(index.locate([1.55, .75, .55])[0], "bathroom")
        self.assertEqual(index.locate([1.55, 3.5, .55])[0], "upper")
        self.assertEqual(index.locate([1.55, 3.5, .55])[1]["candidates"][0]["floor"], 9)

    def test_rebind_after_region_partition_preserves_object_and_geometry(self):
        f, regions = fixture()
        obj = {"position": [1.55, .8, .55], "region": "old_scope",
               "category": "toilet", "targets": [{"node": "dining_view"}],
               "views": [{"node": "dining_view"}]}
        data = {"source": {}, "semantic": {"regions": regions, "entities": {"toilet": obj}}}
        bind_object_regions(data, [f])
        self.assertEqual(obj["region"], "bathroom")
        self.assertEqual(obj["category"], "toilet")
        self.assertEqual(obj["targets"], [{"node": "dining_view"}])
        self.assertEqual(data["semantic_observation_audit"]["object_region_binding"]["counts"],
                         {"position_cell": 1})
        self.assertEqual(data["source"]["object_region_binding_protocol"], "object_position_region_cells_v3")

if __name__ == "__main__":
    unittest.main()
