"""Room physical ownership is independent of navigation and never fills unknowns."""
import unittest
from copy import deepcopy
import numpy as np
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.reasoning.object_regions import ObjectRegionIndex, bind_object_regions
from cognitive_vln.reasoning.region_footprints import build_region_footprints, PROTOCOL


def floor_from_masks(nav, occupied, *, floor_id=0, ground=0., free=None, hazard=None):
    if free is None:
        free=nav.copy()
    return Floor(floor_id,ground,.1,(0,0),free,occupied,
                 np.ones_like(nav,dtype=float),nav,hazard=hazard)


def leaf(floor, cells, category):
    return {"floor":floor,"category":category,"cells":[list(c) for c in cells],
            "anchors":["node"],"nodes":["node"]}


class FootprintTests(unittest.TestCase):
    def test_large_unwalkable_furniture_belongs_to_room_without_new_navigation(self):
        nav=np.zeros((40,8),bool);nav[:6,:]=True
        occupied=np.zeros_like(nav);occupied[6:30,:]=True
        f=floor_from_masks(nav,occupied)
        regions={"room":leaf(0,np.argwhere(nav),"living room")}
        original_floor=deepcopy(f.dictionary());original_cells=deepcopy(regions["room"]["cells"])
        obj={"category":"curtain","position":[2.75,1.3,.45]}
        data={"source":{},"semantic":{"regions":regions,"entities":{"curtain":obj}}}
        bind_object_regions(data,[f],require_bound=True)
        self.assertEqual(obj["region"],"room")
        self.assertEqual(obj["region_binding"]["method"],"physical_region_cell")
        self.assertGreater(obj["region_binding"]["candidates"][0]["navigation_distance_m"],1.2)
        self.assertIn([27,4],regions["room"]["physical_cells"])
        self.assertEqual(regions["room"]["cells"],original_cells)
        self.assertEqual(f.dictionary(),original_floor)
        self.assertFalse(f.nav[27,4])
        self.assertEqual(data["source"]["region_physical_footprint_protocol"],PROTOCOL)

    def test_unknown_hazard_and_disconnected_occupancy_not_assigned(self):
        nav=np.zeros((14,6),bool);nav[:3,:]=True
        occupied=np.zeros_like(nav);occupied[3:5,:]=True;occupied[9:,:]=True
        hazard=np.zeros_like(nav);hazard[4,2]=True
        f=floor_from_masks(nav,occupied,hazard=hazard)
        regions={"r":leaf(0,np.argwhere(nav),"room")}
        build_region_footprints(regions,[f])
        idx=ObjectRegionIndex(regions,[f])
        for x,z in [(4,2),(6,2),(9,2)]:
            self.assertNotIn([x,z],regions["r"]["physical_cells"])
            self.assertIsNone(idx.locate([(x+.5)*.1,.8,(z+.5)*.1])[0])
        self.assertEqual(idx.locate([.35,.8,.25])[0],"r")

    def test_shared_wall_not_guessed_and_gpt_can_select_existing_leaf(self):
        nav=np.zeros((11,7),bool);nav[:5,:]=True;nav[6:,:]=True
        occupied=np.zeros_like(nav);occupied[5,:]=True
        f=floor_from_masks(nav,occupied)
        regions={"left":leaf(0,np.argwhere(nav[:5,:]),"bedroom"),
                 "right":leaf(0,np.argwhere(nav & (np.indices(nav.shape)[0]>=6)),"living room")}
        build_region_footprints(regions,[f])
        idx=ObjectRegionIndex(regions,[f])
        obj={"category":"picture","position":[.55,1.2,.35],"evidence_refs":["f:front"]}
        idx.bind(obj)
        self.assertIsNone(obj["region"])
        self.assertEqual({c["region"] for c in obj["region_binding"]["review_candidates"]},{"left","right"})
        self.assertIn([5,3],regions["left"]["physical_boundary_cells"])
        self.assertIn([5,3],regions["right"]["physical_boundary_cells"])
        data={"source":{},"semantic":{"regions":regions,"entities":{"picture":obj}},
              "frames":{"f":{"views":{"front":{}}}}}
        bind_object_regions(data,[f])
        groups=data["semantic_observation_audit"]["region_physical_footprints"]["boundary_groups"]
        ident=next(k for k,g in groups.items() if [5,3] in g["cells"])
        data["semantic"]["region_boundary_reviews"][ident]={
            "assignments":{"right":[[5,3]]},"evidence_refs":["f:front"]}
        bind_object_regions(data,[f],require_bound=True)
        self.assertEqual(obj["region"],"right")
        self.assertEqual(obj["region_binding"]["method"],"physical_region_cell")
        self.assertIn([5,3],regions["right"]["physical_cells"])
        self.assertNotIn([5,3],regions["left"]["physical_boundary_cells"])
        self.assertFalse(f.nav[5,3])

    def test_far_surface_competitors_are_reviewed_even_with_unequal_distances(self):
        nav=np.zeros((42,6),bool);nav[:4,:]=True;nav[36:,:]=True
        occupied=np.zeros_like(nav);occupied[4:36,:]=True
        f=floor_from_masks(nav,occupied)
        regions={"left":leaf(0,np.argwhere(nav & (np.indices(nav.shape)[0]<4)),"bedroom"),
                 "right":leaf(0,np.argwhere(nav & (np.indices(nav.shape)[0]>=36)),"living room")}
        build_region_footprints(regions,[f])
        region,audit=ObjectRegionIndex(regions,[f]).locate([1.75,1.,.25])
        self.assertIsNone(region)
        self.assertEqual(audit["method"],"ambiguous")
        self.assertEqual({c["region"] for c in audit["review_candidates"]},{"left","right"})
        self.assertGreater(abs(audit["review_candidates"][0]["navigation_distance_m"]-
                               audit["review_candidates"][1]["navigation_distance_m"]),.15)

    def test_parent_owns_internal_leaf_seam_but_not_external_one(self):
        nav=np.ones((9,5),bool);nav[2,:]=False;nav[5,:]=False
        f=floor_from_masks(nav,~nav)
        x=np.indices(nav.shape)[0]
        regions={rid:leaf(0,np.argwhere(nav & mask),rid) for rid,mask in
                 [("a",x<2),("b",(x>2)&(x<5)),("c",x>5)]}
        groups={"parent":{"floor":0,"leaf_regions":["a","b"],"area_m2":.2}}
        build_region_footprints(regions,[f],groups)
        self.assertIn([2,2],groups["parent"]["physical_cells"])
        self.assertNotIn([5,2],groups["parent"]["physical_cells"])
        self.assertIn([5,2],groups["parent"]["physical_boundary_cells"])
        self.assertEqual(groups["parent"]["area_m2"],.2)

    def test_floor_height_still_prevents_wrong_storey(self):
        nav=np.zeros((28,4),bool);nav[:5,:]=True
        occupied=~nav
        low=floor_from_masks(nav.copy(),occupied.copy(),floor_id=0)
        high=floor_from_masks(nav.copy(),occupied.copy(),floor_id=1,ground=2.8)
        regions={"low":leaf(0,np.argwhere(nav),"bedroom"),"high":leaf(1,np.argwhere(nav),"office")}
        build_region_footprints(regions,[low,high])
        idx=ObjectRegionIndex(regions,[low,high])
        self.assertEqual(idx.locate([2.35,1.2,.25])[0],"low")
        self.assertEqual(idx.locate([2.35,3.7,.25])[0],"high")


if __name__=="__main__":
    unittest.main()
