"""Checks for full instance attention and counterfactual executor branches."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cognitive_vln.map_policy.candidates import RouteState
from cognitive_vln.map_policy.dataset import Segment
from keypoint_layers import FlatGraph, relations
from keypoint_model import KeypointMap, KeypointMaps
from keypoint_paths import PointIndex, shortest_path
from keypoint_policy import KeypointPolicy, PlanMemory, marginals, relative, score_pairs
from keypoint_search import search
from keypoint_supervision import inputs, pose
from keypoint_tree import ancestry, device_roads, roads


@pytest.fixture
def case():
    torch.manual_seed(12)
    xyz = np.array([[0,0,0], [1,0,0], [1,0,-1], [2,0,0], [3,0,0], [7,0,0],
                    [1,0,1], [1,0,2]], np.float32)
    edges = [(0,1), (1,2), (1,3), (3,4), (2,1), (1,0), (4,3), (3,1), (4,2)]
    graph = SimpleNamespace(links={i:{} for i in range(6)}, xyz=xyz)
    for a,b in edges:
        path = [xyz[a], xyz[b]]
        if (a,b) == (1,3):
            path.insert(1, xyz[3] + [0,0,1])
        graph.links[a][b] = SimpleNamespace(path=path, length=float(np.linalg.norm(xyz[a]-xyz[b])))
    graph.edge = lambda a,b: graph.links[a][b]
    idx = PointIndex(graph)
    links = torch.tensor(edges+[(6,2)]).T
    membership = torch.ones(8,1)
    membership[7] = 0
    features = torch.zeros(len(edges)+1,7)
    features[-1,-1] = 1
    m = KeypointMap(scene="test", ids=list(range(8)), local=None, native=None,
                    xyz=torch.tensor(xyz), kind=torch.tensor([0]*6+[1,2]), valid=torch.ones(8,dtype=torch.bool),
                    regions=torch.tensor([7]), descriptions=torch.randn(8,768), flags=torch.zeros(8,2),
                    links=links, link_features=features, link_counts=torch.bincount(links[1],minlength=8),
                    members=membership, index=idx, rows=torch.arange(6), approach=torch.zeros(8,dtype=torch.bool),
                    passages=torch.empty((2,0), dtype=torch.long))
    config = dict(model=dict(hidden_dim=32, attention_heads=4, dropout=0., text_dim=768,
                             language_ffn_dim=64, interaction_rounds=2),
                  history=dict(num_layers=2), policy=dict(edge_budget=117),
                  training=dict(initial_goal_share=.5, compare_routes=True),
                  map_architecture=dict(layers=3))
    net = KeypointPolicy(config)
    maps = KeypointMaps.__new__(KeypointMaps)
    torch.nn.Module.__init__(maps)
    maps.model = FlatGraph(config)
    maps.allowed, maps.unseen, maps.memories, maps.device = {"test"}, set(), {"test":m}, m.xyz.device
    return net,maps,m


def segment(m, seq, choices, words=None):
    state = RouteState(m.index.graph, seq[0], [0.,0.,0.,1.])
    samples,events = [],[]
    for t,node in enumerate(seq):
        if t:
            state.advance(node)
        events.append(state.event)
        if t in choices:
            samples.append(pose(t,seq[0],state.initial_rotation,node,m.xyz[node].tolist(),state.rotation))
    if words is None:
        words = torch.randn(5,768)
    return Segment("test","ep",words,events,samples)


def test_ancestry_matches_executor_without_leaking_siblings(case):
    net, maps, m = case
    x = inputs([segment(m,[0,1,3,4],[0,1,3])], m)
    tree = x["tree"]
    mask = ancestry(tree, x["predecessor"],117)
    for i,start in enumerate([0,1,4]):
        t = tree["valid"].size(1)
        for col in range(5):
            expected = [] if start == col else shortest_path(m.index.graph,start,col)[0]
            assert int(tree["depth"][i,col]) == len(expected)
            assert set(mask[i,t+col,t:].nonzero().flatten().tolist()) == set(expected)
            assert torch.equal(mask[i,t+col,:t],tree["valid"][i])
        assert not mask[i,:t,t:].any()
    assert mask[0,t+2,t+1] and not mask[0,t+2,t+3]
    assert not mask[0,t+2,t+5]


def test_heading_follows_last_segment_of_bend(case):
    _,_,m = case
    x = inputs([segment(m,[0,1,3],[0,2])], m)
    t = x["tree"]["valid"].size(1)
    torch.testing.assert_close(x["tree"]["heading"][0,t+3], -x["rotation"][1,(0,2),2])
    side = relative(torch.tensor([[1.,0.],[1.,0.]]),torch.tensor([[0.,-1.],[0.,1.]]))
    torch.testing.assert_close(side, torch.tensor([[0.,1.],[0.,-1.]]))


def test_previews_and_actual_events_use_identical_history_and_order(case):
    net,maps,m=case
    net.eval()
    mem=maps(m)
    s=segment(m,[0,1,3,4],[0,3])
    x=inputs([s],m)
    h,_,_=net.history(mem,x["tree"],x["predecessor"],x["initial_rotation"],x["visits"])
    t=x["tree"]["valid"].size(1)
    for i,node in enumerate((1,3,4),1):
        torch.testing.assert_close(h[0,t+node],h[1,i],atol=2e-6,rtol=1e-5)
    # The context at the real start never depends on the demonstrated suffix.
    x2=inputs([segment(m,[0,1,2],[0,2],s.words)],m)
    a,b=(net(net.encode(mem),z) for z in (x,x2))
    for field in ("goal","points","stop"):
        torch.testing.assert_close(getattr(a,field)[0],getattr(b,field)[0],atol=1e-5,rtol=1e-5)


def test_full_segment_matches_live_compaction_and_gradients(case):
    net,maps,m=case
    net.eval()
    a=segment(m,[0,1,3,4,2],[0,2,4])
    b=segment(m,[2,1,0],[0,2])
    mem=net.encode(maps(m))
    packed=net(mem,inputs([a,b],m))
    previous=None
    for ids,starts in [([0,3],[0,0]),([1,4],[2,2]),([2],[4])]:
        segs=[segment(m,[u for _,u in s.events[:t+1]],[t],s.words)
              for t,s in zip(starts,[a,b])]
        now=net(mem,inputs(segs,m),memory=previous)
        for field in ("goal","points","stop"):
            torch.testing.assert_close(getattr(now,field),getattr(packed,field)[ids],atol=1e-5,rtol=1e-5)
        previous=now.memory.select([0] if ids==[1,4] else list(range(len(ids))))
    packed.points[2,1].backward()
    for module in (net.navigation.gate,net.navigation.path,net.navigation.query,
                   net.history,net.reader.rounds,maps.model.text,maps.model.layers):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())


def test_marginals_and_pair_loss_match_dense_enumeration(case):
    net,maps,m=case
    x=inputs([segment(m,[0,1,2],[0,1,2])],m)
    y=net(net.encode(maps(m)),x)
    dist,hops,_=device_roads(m.index,m.rows.device)
    z=score_pairs(y.route_key,y.goal_query,y.distance_weight,dist,hops,y.remaining)
    z=z+y.prior[:,None]
    torch.testing.assert_close(y.goal[:,:5], z.logsumexp(1)[:,:5])
    torch.testing.assert_close(y.points[y.remaining>=0],z.logsumexp(2)[y.remaining>=0])
    assert y.points[:,5].isneginf().all() and y.goal[:,5].isneginf().all()
    w=torch.tensor([[1,2,-1],[2,-1,-1]])
    g=torch.tensor([4,4])
    lp = y.pair_logp(torch.arange(2),w,g)
    full = z.flatten(1).log_softmax(1).view_as(z)
    original = torch.stack([full[0,1,4], full[0,2,4], full[1,2,4]])
    torch.testing.assert_close(lp[w>=0],original)
    params = (y.route_key,y.goal_query,y.distance_weight)
    for v,t in zip(torch.autograd.grad(lp[w>=0].sum(),params,retain_graph=True),
                   torch.autograd.grad(original.sum(),params),strict=True):
        torch.testing.assert_close(v,t,atol=2e-5,rtol=1e-5)


def test_goal_can_reverse_route_preference_under_identical_feasibility():
    key=torch.eye(2)[None]
    q=torch.tensor([[[3.,0.],[0.,2.]]])
    z=score_pairs(key,q,torch.zeros(1,2),torch.zeros(2,2),torch.zeros(2,2),torch.ones(1,2))
    assert z.argmax(1).tolist()==[[0,1]]


def test_budget_excludes_only_impossible_pairs_and_allows_direct_arrival(case):
    _,_,m=case
    dist,hops,*_=roads(m.index)
    key=torch.ones(1,6,2)
    query=torch.ones_like(key)
    z=score_pairs(key,query,torch.zeros(1,6),torch.tensor(dist),torch.tensor(hops),
                  torch.tensor([[-1,0,1,2,3,-1]]))
    assert (z[0,0] < -1e20).all()
    assert (z[0,1] > -1e20).nonzero().flatten().tolist()==[1]
    assert (z[0,2] > -1e20).nonzero().flatten().tolist()==[1,2]
    assert z[0,3,5] < -1e20


def test_dead_end_stops_without_nan_and_cannot_reuse_prior(case):
    net,maps,m=case
    x=inputs([segment(m,[5],[0])],m)
    y=net(net.encode(maps(m)),x,PlanMemory(torch.tensor([[.2,.2,.2,.2,.2,0.]])))
    assert not search(y)[0].nodes
    assert y.points.isneginf().all() and y.memory.goal.tolist()==[[0.,0.,0.,0.,0.,1.]]
    assert torch.isfinite(y.stop).all()


def test_graph_direct_evidence_and_no_training_on_validation(case):
    _,maps,m=case
    u,v,kind,*_=relations(m)
    assert ((u==6)&(v==2)&(kind==1)).any()
    assert ((u==6)&(v==7)&(kind==4)).any()
    assert not (m.rows==6).any()
    a=maps(m)
    words=m.descriptions.clone()
    words[6]=torch.randn_like(words[6])
    changed=replace(m,descriptions=words)
    maps.memories[m.scene]=changed
    b=maps(changed)
    torch.testing.assert_close(a.native[:6],b.native[:6])
    assert not torch.equal(a.native[6],b.native[6]) and not torch.equal(a.local[2],b.local[2])
    maps.allowed.clear()
    maps.unseen.add(m.scene)
    with pytest.raises(ValueError):
        maps(changed)
    maps.eval()
    with pytest.raises(ValueError):
        maps(changed)
    with torch.no_grad():
        maps(changed)


@pytest.mark.parametrize("inside,kind", [((), "never_entered"), ((1,), "passed_between_decisions"),
                                          ((2,), "decision_in_range")])
def test_saved_route_failure_types(inside,kind):
    from keypoint_review import classify
    before = dict(scene="s",nodes=[0,2],metrics={"success":True})
    run = dict(scene="s",nodes=[0,1,2,3],status="STOP",metrics={"success":False},
               decisions=[dict(node=0,decision="GO_TO",goal_top5=[4,1,2]),
                          dict(node=2,decision="GO_TO",goal_top5=[3]),
                          dict(node=3,decision="STOP",goal_top5=[3])])
    stats,row=classify(run,before,set(inside))
    assert row["failure"]==kind and stats["lost"]==stats[kind]==1
    assert row["first_changed_physical_step"]==1 and stats["moves"]==2
    assert row["first_goal"]==("second_to_fifth" if inside else "absent")


def test_previews_never_depend_on_which_other_branches_were_evaluated(case):
    net,maps,m=case
    x=inputs([segment(m,[0],[0])],m)
    mem=maps(m)
    tree=x["tree"]
    args=x["predecessor"],x["initial_rotation"],x["visits"]
    clean=net.history(mem,tree,*args)[0]
    # Change the arrival length on the sibling branch through 3, holding the
    # map, initial pose and executed history constant.
    altered=tree["lengths"].clone()
    altered[0,1+3]+=20.
    after=net.history(mem,dict(tree,lengths=altered),*args)[0]
    torch.testing.assert_close(clean[0,[0,1+1,1+2]],after[0,[0,1+1,1+2]])
    assert not torch.equal(clean[0,1+4],after[0,1+4])
