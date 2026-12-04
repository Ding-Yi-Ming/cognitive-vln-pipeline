"""Offline region partition tests with no simulator, model or official ground truth."""
from copy import deepcopy
import unittest

import numpy as np

from cognitive_vln.v2.geometry import Floor
from cognitive_vln.v3.region_refine import (connected, partition, select_views, split_region,
                                             validate_review)


def fixture():
    # Two small rooms joined by one actual narrow corridor. The remaining cells
    # are occupied, and only explicitly verified neighbor links may be traversed.
    free=np.zeros((9,5),dtype=bool)
    free[:4,:]=True; free[5:,:]=True; free[4,2]=True
    links=set()
    for x,z in zip(*np.where(free)):
        for dx,dz in ((1,0),(0,1)):
            q=(int(x+dx),int(z+dz))
            if q[0]<9 and q[1]<5 and free[q]:
                links.add(tuple(sorted(((int(x),int(z)),q))))
    clear=np.where(free,.40,0.);clear[4,2]=.12
    floor=Floor(0,0.,.25,(0,0),free,~free,clear,free,links=links)
    nodes={n:{"cell":list(p),"position":floor.xyz(p),"floor":0,"clearance_m":float(clear[p])}
           for n,p in (("a",(1,1)),("b",(2,3)),("c",(6,1)),("d",(7,3)))}
    index={"f1:front":"a","f2:front":"b","f3:front":"c","f4:front":"d","f1:left":"a"}
    parent={"nodes":list(nodes),"cells":[list(map(int,p)) for p in np.argwhere(free)],
            "floor":0,"anchors":["a"],"evidence_refs":list(index),"label":"suite","category":"suite"}
    patch={"parts":[{"category":"bedroom","features":[],"status":"confirmed","evidence_refs":["f1:front","f2:front"]},
                    {"category":"bathroom","features":[],"status":"confirmed","evidence_refs":["f3:front","f4:front"]}],
           "boundary_kind":"doorway","boundary_evidence":["f2:front","f3:front"]}
    data={"source":{"scene":"fixture"},"semantic":{"regions":{"r":parent}},"geometry":{"nodes":nodes}}
    return floor,nodes,index,parent,patch,data


class RegionRefinementTests(unittest.TestCase):
    def test_split_preserves_cells_nodes_and_connectivity(self):
        f,nodes,index,parent,patch,data=fixture()
        old=deepcopy(parent)
        children=split_region("r",parent,patch,f,nodes,index)
        self.assertEqual(len(children),2)
        self.assertEqual(parent,old)
        sets=[{tuple(v) for v in c["cells"]} for c in children.values()]
        self.assertEqual(set.union(*sets),{tuple(v) for v in parent["cells"]})
        self.assertFalse(sets[0]&sets[1])
        for cells in sets:
            self.assertTrue(connected(f,cells))
        self.assertEqual([c["category"] for c in children.values()],["bedroom","bathroom"])
        self.assertEqual(children["r.part_01"]["nodes"],["a","b"])
        self.assertEqual(children["r.part_02"]["nodes"],["c","d"])
        self.assertEqual(children["r.part_01"]["evidence_refs"],["f1:front","f2:front","f1:left"])

    def test_multiple_views_same_station_do_not_create_room(self):
        f,nodes,index,parent,patch,_=fixture()
        patch["parts"][1]["evidence_refs"]=["f1:left","f3:front"]
        with self.assertRaisesRegex(ValueError,"same observation station"):
            split_region("r",parent,patch,f,nodes,index)

    def test_unobserved_connection_does_not_become_region(self):
        f,_,_,parent,_,_=fixture()
        f.links={e for e in f.links if not (min(x[0] for x in e)==3 and max(x[0] for x in e)==4)}
        with self.assertRaisesRegex(ValueError,"connected parts"):
            partition(f,parent,[{(1,1)},{(2,3)}])

    def test_disconnected_multi_seed_group_is_rejected(self):
        f,_,_,parent,_,_=fixture()
        # Middle seeds separate two outer seeds of one proposed room.
        seeds=[{(1,1),(7,1)},{(3,2),(5,2)}]
        # Build an unambiguous 1-D fixture to enforce disconnection.
        nav=np.ones((7,1),dtype=bool)
        f=Floor(0,0.,.1,(0,0),nav,~nav,np.ones_like(nav,dtype=float),nav)
        with self.assertRaisesRegex(ValueError,"connected parts"):
            partition(f,{"cells":[[i,0] for i in range(7)]},[{(0,0),(6,0)},{(3,0)}])

    def test_review_cannot_use_unoffered_view_or_unknown_parent(self):
        _,_,index,_,patch,data=fixture()
        review={"scene":"fixture","regions":{"r":patch}}
        self.assertIs(validate_review(review,data,index,list(index)),review)
        with self.assertRaises(ValueError):
            validate_review(review,data,index,["f1:front","f2:front","f3:front"])
        review["regions"]["fake"]=review["regions"].pop("r")
        with self.assertRaises(ValueError):
            validate_review(review,data,index,list(index))

    def test_view_selection_prioritizes_distinct_spatial_stations(self):
        _,_,index,_,_,data=fixture()
        selected=select_views(data,index,limit=4)
        self.assertEqual(len({index[ref] for ref in selected}),4)


if __name__=="__main__":
    unittest.main()
