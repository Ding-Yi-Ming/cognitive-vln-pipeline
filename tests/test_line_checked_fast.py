"""Exact raster path validation, including verified stair links and corners."""
import unittest

import numpy as np

from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.navigation import _line_checked_reference, line_checked


class FastLineTests(unittest.TestCase):
    def floor(self, *, links=None, heights=None, offsets=None, nav=None, free=None):
        shape=(7,8)
        nav=np.ones(shape,dtype=bool) if nav is None else nav
        free=nav.copy() if free is None else free
        return Floor(0,.1,.1,[-3,4],free,np.zeros(shape,dtype=bool),
                     np.ones(shape),nav,links=links,heights=heights,offsets=offsets)

    def test_verified_links_and_diagonal_corners(self):
        floor=self.floor(links=set())
        a,b=floor.xyz((2,2)),floor.xyz((3,2))
        self.assertFalse(line_checked(floor,a,b))
        floor.links.add(((2,2),(3,2)))
        self.assertTrue(line_checked(floor,a,b))
        floor.links=None
        b=floor.xyz((3,3))
        floor.nav[2,3]=floor.nav[3,2]=False
        self.assertFalse(line_checked(floor,a,b))
        self.assertFalse(_line_checked_reference(floor,a,b))

    def test_height_skip_and_unusual_dtype(self):
        floor=self.floor(heights=np.full((7,8),.3),offsets=np.zeros((7,8,2)))
        for y in (.059999999999, .06,.060000000001,.3,.54,.540000000001):
            a,b=floor.xyz((2,2)),floor.xyz((3,3))
            a[1]=b[1]=y
            for skip in (0., .04, .3, 2.):
                self.assertEqual(line_checked(floor,a,b,skip),_line_checked_reference(floor,a,b,skip))
                a32,b32=np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32)
                self.assertEqual(line_checked(floor,a32,b32,skip),_line_checked_reference(floor,a32,b32,skip))

    def test_random_linked_and_legacy_maps(self):
        rng=np.random.default_rng(173)
        for index in range(10):
            shape=(7,8)
            nav=rng.random(shape)>.2
            free=rng.random(shape)>.1
            heights=rng.uniform(-.12,.32,size=shape)
            offsets=rng.uniform(-.02,.02,size=(*shape,2))
            links=None
            if index%2:
                links=set()
                for x,z in np.ndindex(shape):
                    for dx,dz in ((0,1),(1,-1),(1,0),(1,1)):
                        q=(x+dx,z+dz)
                        if 0<=q[0]<shape[0] and 0<=q[1]<shape[1] and rng.random()>.4:
                            links.add(tuple(sorted(((x,z),q))))
            floor=self.floor(links=links,heights=heights if index%3 else None,
                             offsets=offsets,nav=nav,free=free)
            for _ in range(140):
                a,b=rng.uniform([-.5,-.15,.2],[.6,.45,1.4],size=(2,3)).tolist()
                skip=float(rng.choice([0.,.02,.16,.4]))
                self.assertEqual(line_checked(floor,a,b,skip),_line_checked_reference(floor,a,b,skip))


if __name__=="__main__":
    unittest.main()
