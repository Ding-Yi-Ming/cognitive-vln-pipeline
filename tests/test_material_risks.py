"""Risk routing and measured-only geometry guards (CPU tests)."""
import numpy as np

from cognitive_vln.pipeline.material_risk import active_material_prompts,risk_proposal
from cognitive_vln.pipeline.material_recovery import vertical_recovery,foreground_recovery
from cognitive_vln.pipeline.depth_quality import DepthQuality
from cognitive_vln.pipeline.object_fusion import DEFAULT_POLICY,supported
from cognitive_vln.v3.landmark_mapping import fixed_landmark_prompts
from cognitive_vln.v2.object_vocabulary import BASE_OBJECTS

CAM={"position":[0.,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
     "fx":80.,"fy":80.,"cx":49.5,"cy":49.5,"width":100,"height":100}

def test_material_prompts_keep_canonical_vocabulary():
    active=active_material_prompts(BASE_OBJECTS)
    assert set(BASE_OBJECTS)<=set(fixed_landmark_prompts())
    assert "glass table" in active and "glass cabinet" in active
    assert all(v[0] in BASE_OBJECTS for v in active.values())
    row=risk_proposal({"category":"unlabeled","proposal_hint":"cabinet",
                       "proposal_alternatives":[{"category":"glass cabinet"}]},BASE_OBJECTS)
    assert row["material_hint"]=="glass" and row["surface_risk_profile"]=="vertical"
    assert row["proposal_hint"]=="cabinet"
    unrelated=risk_proposal({"proposal_hint":"table",
                             "proposal_alternatives":[{"category":"glass bottle"}]},BASE_OBJECTS)
    assert unrelated.get("material_hint")=="unknown" and not unrelated.get("material_prompt")
    assert risk_proposal({"proposal_hint":"mirror"},BASE_OBJECTS)["surface_risk_profile"]=="vertical"

def test_vertical_background_not_recovered():
    depth=np.full((100,100),3.,np.float32)
    v,u=np.nonzero(np.pad(np.ones((40,40),bool),30))
    keep,audit=vertical_recovery(depth,v,u,depth[v,u]>0,CAM,10.)
    assert keep is None
    assert audit["reason"]=="no_foreground_edge_contrast"

def test_vertical_foreground_edges_not_transmitted_background():
    depth=np.full((100,100),3.,np.float32)
    mask=np.zeros(depth.shape,bool);mask[30:70,30:70]=True
    depth[30:70,30:32]=2.;depth[30:70,68:70]=2.
    v,u=np.nonzero(mask)
    keep,audit=vertical_recovery(depth,v,u,depth[v,u]>0,CAM,10.)
    assert keep is not None and np.all(depth[v[keep],u[keep]]==2.)
    assert audit["reason"]=="measured_vertical_edge_surface"
    obs={"center_xyz":[0,1,-2],"bounds_xyz":[[-.5,.5,-2],[.5,1.5,-2]],
         "surface_risk_profile":"vertical","depth_quality":audit,
         "mask_pixels":len(u),"depth_supported_pixels":int(keep.sum())}
    assert supported(obs,DEFAULT_POLICY)
    assert not supported({**obs,"surface_risk_profile":None},DEFAULT_POLICY)

def test_compact_measured_foreground_reuses_depth_graph():
    depth=np.full((100,100),3.,np.float32)
    mask=np.zeros(depth.shape,bool);mask[30:70,30:70]=True
    depth[33:38,33:47]=2.
    v,u=np.nonzero(mask)
    keep,audit=foreground_recovery(depth,v,u,depth[v,u]>0,CAM,10.,
                                    DepthQuality(),DEFAULT_POLICY,"compact")
    assert keep is not None and np.all(depth[v[keep],u[keep]]==2.)
    assert audit["reason"]=="measured_sparse_foreground"
    depth[:]=3.
    keep,_=foreground_recovery(depth,v,u,depth[v,u]>0,CAM,10.,
                               DepthQuality(),DEFAULT_POLICY,"compact")
    assert keep is None
