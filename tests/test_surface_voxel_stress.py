"""Synthetic stress cases, not a claim of real-world precision or recall."""
import unittest
import numpy as np
import collections
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.pipeline.object_fusion import evidence_policy
from cognitive_vln.pipeline.surface_voxels import encode_surface,FIELD
p=evidence_policy({})
rng=np.random.default_rng(173)
# Each scenario intentionally stresses a specific ambiguity. Labels are
# defined by synthetic physical object IDs, not assigned from the algorithm.
SCENARIOS=[
 ('same_overlap',True),('same_hidden_gap',True),('same_single_frame',True),
 ('same_over_span',True),('same_covisible_fragments',True),
 ('distinct_adjacent',False),('distinct_parallel_diagonal',False),
 ('distinct_other_floor',False),('distinct_covisible_diagonal',False),
 ('distinct_reflection_near',False),('distinct_bbox_noise',False),
]
def cloud(x0,x1,z0,z1,theta=0,shift=(0,0),height=0):
 # Dense fixed 3cm grid on observed furniture surfaces; fake data, not scene depth.
 xx,zz=np.meshgrid(np.arange(x0,x1+.001,.03),np.arange(z0,z1+.001,.03))
 xz=np.c_[xx.ravel(),zz.ravel()]
 rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
 xz=xz@rot.T+np.asarray(shift)
 return np.concatenate([np.c_[xz[:,0],np.full(len(xz),y+height),xz[:,1]] for y in [.2,.4,.6,.8]],axis=0)
def make(k,points,n=3,shared=False,reflection=False,bbox_pad=0,side=0,close_override=None):
 lo=points.min(axis=0);hi=points.max(axis=0);c=(lo+hi)/2
 if close_override is not None:c=np.asarray(close_override)
 rows=[]
 frames=[f'f{k}{i}' for i in range(n)]
 if shared:frames[0]='shared'
 for i,frame in enumerate(frames):
  d=rng.uniform(-.012,.012,(2,3))
  box=np.array([lo+d[0]-bbox_pad,hi+d[1]+bbox_pad])
  poly=[[.1+.5*side,.1],[.35+.5*side,.1],[.35+.5*side,.4],[.1+.5*side,.4]]
  rows.append({'frame':frame,'values':{'category':'sofa','bounds_xyz':box.tolist(),'center_xyz':c.tolist(),
               'polygon':poly,'depth_supported_pixels':800,'mask_pixels':1000,'confidence':.85,
               'camera_xyz':(c+np.array([i*.35,1.2,2.])).tolist(),'possible_reflection':reflection,FIELD:encode_surface(points)}})
 return {'source':'sam31_rgbd','kind':'landmark','category':'sofa','position':c.tolist(),'confidence':.85,
         'views':frames,'evidence_refs':frames,'anchors':[str(k)],'attributes':rows}
def run(name):
 theta=rng.uniform(-np.pi,np.pi);t=rng.uniform(-.04,.04,2)
 gap=rng.uniform(.08,.25);n=3;shared=False;reflect=False;pad=0;special=False
 if name=='same_overlap':
  a=cloud(0,1.5,0,.9,theta,t);b=cloud(.78,2.3,0,.9,theta,t)
 elif name=='same_hidden_gap':
  # camera coverage gaps on same sofa
  a=cloud(0,1.1,0,.8,0,t);b=cloud(1.1+gap,2.8,0,.8,0,t)
 elif name=='same_single_frame':
  a=cloud(0,1.6,0,.7,0,t);b=cloud(1.0,2.3,0,.7,0,t);n=1
 elif name=='same_over_span':
  a=cloud(0,3.0,0,1,0,t);b=cloud(2.32,5.5,0,1,0,t)
 elif name=='same_covisible_fragments':
  a=cloud(0,1.4,0,.8,0,t);b=cloud(.8,2.5,0,.8,0,t);shared=True;special=True
 elif name=='distinct_adjacent':
  a=cloud(0,1.5,0,.5,0,t);b=cloud(0,1.5,.5+gap,1+gap,0,t)
 elif name in ('distinct_parallel_diagonal','distinct_covisible_diagonal'):
  theta=rng.uniform(.5,1.07);a=cloud(0,2.0,0,.4,theta,t);b=cloud(0,2.0,.4+gap,.8+gap,theta,t)
  shared=name=='distinct_covisible_diagonal'
 elif name=='distinct_other_floor':
  a=cloud(0,1.8,0,.5,theta,t);b=cloud(0,1.8,0,.5,theta,t,height=2.8)
 elif name=='distinct_reflection_near':
  a=cloud(0,1.4,0,.6,0,t);b=cloud(0,1.4,.8,1.4,0,t);reflect=True
 elif name=='distinct_bbox_noise':
  a=cloud(0,1.5,0,.5,0,t);b=cloud(0,1.5,.5+gap,1.+gap,0,t);pad=.12
 r1=make('a',a,n=3,shared=shared,side=0,bbox_pad=pad)
 r2=make('b',b,n=n,shared=shared,side=1,bbox_pad=pad,reflection=reflect,
         close_override=np.array(r1['position'])+np.array([.25,0,0]) if reflect else None)
 if special:
  # One co-visible image has genuinely disjoint masks for different parts
  # of the same couch; other independent views overlap.
  r1['attributes'][0]['values']['bounds_xyz'][1][0]=.65+t[0]
  r2['attributes'][0]['values']['bounds_xyz'][0][0]=1.35+t[0]
 rows={}
 for label, row in [('a',r1),('b',r2)]:
  for i,obs in enumerate(row['attributes']):
   obs['values']['_synthetic_object']=label
   rows[f'{label}{i}']={**row,'views':[obs['frame']],'evidence_refs':[obs['frame']],'attributes':[obs]}
 consolidate_mask_graph(rows,p)
 merged=any(len({o['values']['_synthetic_object'] for o in row['attributes']})>1 for row in rows.values())
 rng.uniform(0,.05,3)  # keep the fixed experimental random sequence
 return merged
class SurfaceVoxelStressTests(unittest.TestCase):
 def test_440_synthetic_pair_cases(self):
  # A conservative automatic merge must abstain on hidden-gap, single-view
  # and co-visible long fragments; those require visual instance review.
  rng.bit_generator.state=np.random.default_rng(173).bit_generator.state
  results=collections.defaultdict(lambda:[0,0])
  for name,truth in SCENARIOS:
   for _ in range(40):
    merged=run(name)
    results[name][0]+=merged
    results[name][1]+=merged==truth
  tp=sum(results[n][0] for n,t in SCENARIOS if t)
  fp=sum(results[n][0] for n,t in SCENARIOS if not t)
  self.assertEqual(fp,0)
  self.assertGreaterEqual(tp,40)

if __name__=="__main__":
 unittest.main()
