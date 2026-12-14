import unittest
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from cognitive_vln.mapping.passage_changes import PassageChanges, HeightColumns

class Floor:
    def __init__(self, origin, shape=(24,24), ident=0):
        self.id=ident; self.origin=np.array(origin); self.y=.0; self.cell=.1
        self.free=np.ones(shape,bool); self.nav=self.free.copy(); self.walk=np.zeros(shape,bool)
        self.support_boundary=np.zeros(shape,bool); self.heights=np.zeros(shape); self.offsets=np.zeros((*shape,2))
    def xyz(self, c):
        x,z=(np.asarray(c)+self.origin+.5)*self.cell
        if self.offsets is not None and self.nav[c]: x,z=np.array([x,z])+self.offsets[c]
        return [float(x),float(self.heights[c]) if self.heights is not None and self.free[c] else self.y,float(z)]

def old_rasters(floors,n):
    tiles=defaultdict(dict); origins=defaultdict(list)
    for f in floors:
        for c in np.argwhere(f.free|f.nav|f.walk):
            idx=tuple(c); key=tuple(c+f.origin); t=tuple(int(v)//n for v in key); p=tuple(f.xyz(idx))
            tiles[t][('nav',f.id),key]=(bool(f.free[idx]),bool(f.nav[idx]),bool(f.walk[idx]),p)
            if f.nav[idx]: origins[f.id,t].append(p)
        for c in np.argwhere(f.support_boundary):
            key=tuple(c+f.origin); t=tuple(int(v)//n for v in key)
            tiles[t][('support_boundary',f.id),key]=True
    return dict(tiles),dict(origins)

class ChangeTests(unittest.TestCase):
    def test_world_raster_exact(self):
        c=PassageChanges(10); f=Floor((-13,-11)); g=Floor((2,9),ident=1); old={}
        for stage in range(7):
            if stage==1: f.nav[20,20]=False; f.walk[3,4]=True
            if stage==2: f.heights[5,5]=.15; f.offsets[4,4]=[.02,-.01]
            if stage==3: f.support_boundary[1,1]=True; f.free[2,2]=False
            if stage==4: f=Floor((-10,-8),shape=(18,19))
            if stage==5: g.nav[:]=False; g.free[:]=False
            if stage==6: f.nav[:]=False; f.free[:]=False
            floors=[f,g]; snapshot,origins=old_rasters(floors,c.n)
            expected={k for k in old.keys()|snapshot.keys() if old.get(k)!=snapshot.get(k)}
            actual,_=c.update_rasters(floors)
            self.assertEqual(actual,expected); self.assertEqual(c.origins,origins)
            self.assertEqual(c.update_rasters(floors)[0],set()); old=snapshot
    def test_column_edits_and_replace(self):
        e=SimpleNamespace(_changed_columns=set()); e.columns=HeightColumns(e._changed_columns.update)
        c=PassageChanges(10); e.columns[(1,1)].update({1,2}); e.columns[(-11,2)].add(3)
        self.assertEqual(c.update_columns(e),({(0,0),(-2,0)},2)); self.assertEqual(c.update_columns(e),(set(),0))
        e.columns[(1,1)].discard(1); e.columns[(1,1)] |= {4}; del e.columns[(-11,2)]
        self.assertEqual(c.update_columns(e),({(0,0),(-2,0)},2)); self.assertEqual(dict(c.height_index),{2:{(1,1)},4:{(1,1)}})
        e.columns=HeightColumns(e._changed_columns.update,{(8,9):{5}})
        self.assertEqual(c.update_columns(e),({(0,0)},2)); self.assertEqual(dict(c.height_index),{5:{(8,9)}})
    def test_veto(self):
        c=PassageChanges(10); r={'id':0,'collision':{(1,2)},'walk':set()}; fusion=SimpleNamespace(floors=[r],hazards=SimpleNamespace(keys=lambda ident:{(12,14)}))
        self.assertEqual(c.update_vetoes(fusion),{(0,0),(1,1)}); self.assertEqual(c.update_vetoes(fusion),set())
        r['walk'].add((1,2)); self.assertEqual(c.update_vetoes(fusion),{(0,0)})
    def test_cold_does_not_consume(self):
        e=SimpleNamespace(_changed_columns=set()); e.columns=HeightColumns(e._changed_columns.update)
        c=PassageChanges(10); c.update_columns(e); e.columns[(9,9)].add(1)
        PassageChanges(10).update_columns(e,consume=False); self.assertEqual(c.update_columns(e),({(0,0)},1))
if __name__=='__main__': unittest.main()
