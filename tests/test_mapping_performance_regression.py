"""Exactness and reproducible CPU benchmark for the online mapping hot path."""
import json
from copy import deepcopy
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import pytest
from PIL import Image

from cognitive_vln.mapping.online_perception import OnlinePerception
from cognitive_vln.mapping.processing_ledger import ProcessingLedger,sensor_record,file_hash,combine_responses
from cognitive_vln.mapping.landmark_measurement import directed_mapping_proposals
from cognitive_vln.pipeline.world import World
from cognitive_vln.pipeline.view_pipeline import admit_view
from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
from cognitive_vln.semantic.landmark_mapping import configure_fixed_landmark_mapping,fixed_landmark_prompts
from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState,append_event,atomic_json,digest
from cognitive_vln.semantic.verified_artifacts import verified_digest
from cognitive_vln.sam31_detector import UNLABELED

def camera(x=0.):
    return {"position":[x,1.,0.],"rotation_xyzw":[0.,0.,0.,1.],
            "fx":32.,"fy":32.,"cx":31.5,"cy":31.5,"width":64,"height":64}

def mask(label,polygon=None):
    return {"category":UNLABELED,"proposal_hint":label,"proposal_source":"text","confidence":.9,
            "polygon":polygon or [[.25,.25],[.75,.25],[.75,.75],[.25,.75]]}

def populate(worker,n,label="sofa",polygon=None):
    ref=f"f{n:03}:front";rgb=worker.root/f"{n}.png";dep=worker.root/f"{n}.npz"
    if not rgb.exists():
        Image.new("RGB",(64,64)).save(rgb)
        np.savez_compressed(dep,depth=np.full((64,64),1.5,np.float32))
    record=sensor_record("measured_capture",rgb.name,dep.name,file_hash(rgb),file_hash(dep),camera(.1*n))
    eid,aid=worker.ledger.register(ref,record,rgb,stage="online")
    worker.ledger.detect(eid,aid,"detector",[label],"online",lambda _:{"class_agnostic":True,"detections":[mask(label,polygon)]})
    worker.store.state["evidence_index"][ref]={"canonical_ref":ref,"source":"measured_capture",
        "rgb_sha256":record["rgb_sha256"],"depth_sha256":record["depth_sha256"],
        "camera_pose_world":{"position":camera(.1*n)["position"],"rotation_xyzw":[0.,0.,0.,1.]},
        "camera_intrinsics":{k:camera()[k] for k in ("fx","fy","cx","cy","width","height")}}
    return ref

def old_full_replay(worker):
    mapping=deepcopy(worker.cfg["mapping"]);configure_fixed_landmark_mapping(mapping)
    world=World(worker.cfg["scene"],mapping,worker.cfg["sensors"])
    for e in worker.ledger.replay_inputs("online"):
        eid,aid,did=e["evidence"],e["artifact"],e["detector"];rec=e["record"]
        response=combine_responses(worker.ledger.responses(eid,aid,did),eid=eid,aid=aid,did=did)
        accepted,_=directed_mapping_proposals(response,fixed_landmark_prompts(include_attribute_only=True),
            [x["category"] for x in worker.ledger.photo_requests(eid)],worker.store.state,rec["ref"])
        with np.load(worker.root/rec["depth_path"]) as d:depth=d["depth"]
        admit_view(world,accepted,rec["ref"],depth,rec["camera"],worker.root/rec["rgb_path"],source="sam31_rgbd",calibrated=True)
    return world

def stable(rows):
    # Only timestamps reflect actual computation time. Geometry, IDs,
    # provenance, surfaces, masks and all semantic/graph fields must match.
    out=deepcopy(rows)
    for row in out.values():row.pop("timestamp",None)
    return out

def test_projection_cache_append_rebuild_and_full_maskclustering_equivalence(tmp_path):
    cfg={"scene":"test","mapping":{"cell_m":.1,"floor_bin_m":.48},"sensors":{"radius_m":.1,"depth_max_m":10.}}
    store=SimpleNamespace(root=tmp_path/"agent",state={"working_landmarks":{},"evidence_index":{},"online_instances":{}})
    with OnlinePerception(cfg,tmp_path,store) as worker:
        populate(worker,0)
        worker._fuse()
        assert worker.stats["projected_views"]==1
        populate(worker,1)
        worker._fuse()
        assert worker.stats["projected_views"]==2
        assert worker.stats["raw_world_appends"]==1
        worker._fuse()
        assert worker.stats["fusion_cache_hits"]==1
        # New category on an old frame requires a replay in original view
        # order; only the changed frame may be projected again.
        populate(worker,0,"chair",[[.1,.1],[.3,.1],[.3,.3],[.1,.3]])
        worker._fuse()
        assert worker.stats["projected_views"]==3
        assert worker.stats["projection_cache_hits"]>=1
        old=old_full_replay(worker)
        assert stable(old.entities)==stable(worker.world.entities)
        assert old.sam31_range_counts==worker.world.sam31_range_counts
        consolidate_mask_graph(old.entities,old.object_policy)
        assert stable(old.entities)==stable(worker.fused)
        # A semantic correction invalidates the corresponding cached
        # admission even without a new detector batch.
        store.state["working_landmarks"]["one"]={"semantic_status":"gpt_assessed","proposed_category":"sofa",
            "image_points":{"f000:front":[.5,.5]}}
        worker._fuse()
        assert worker.stats["projected_views"]==4
        old=old_full_replay(worker)
        assert stable(old.entities)==stable(worker.world.entities)
        consolidate_mask_graph(old.entities,old.object_policy)
        assert stable(old.entities)==stable(worker.fused)
        # Cache must not hide changed evidence bytes.
        (tmp_path/"0.png").write_bytes(b"tampered")
        with pytest.raises(ValueError,match="artifact changed"):worker._fuse()

def test_sam_wave_keeps_all_results_and_fuses_once(monkeypatch):
    from collections import Counter
    worker=object.__new__(OnlinePerception)
    worker.stats=Counter();worker._fusion_key="old";worker.ledger=SimpleNamespace(replay_inputs=lambda _: [1])
    calls=[]
    def detect(request,task,decision,*,defer_fusion=False):
        assert defer_fusion
        calls.append(request["frame_refs"][0])
        return {"request":request,"status":"observed","views":[{"status":"admitted"}],"seconds":.01},None
    def fuse():
        calls.append("fusion");worker._fusion_key="new"
        return {"before":2,"after":1}
    monkeypatch.setattr(worker,"execute",detect)
    monkeypatch.setattr(worker,"_fuse",fuse)
    monkeypatch.setattr(worker,"_rows",lambda:{"one":{"position":[0,0,0]}})
    requests=[{"tool":"sam","frame_refs":[f]} for f in ("a","b","c")]
    results=worker.execute_sam_batch(requests,"task","decision")
    assert calls==["a","b","c","fusion"]
    assert [r[0]["request"] for r in results]==requests
    assert [r[1] is not None for r in results]==[False,False,True]
    assert results[-1][0]["fusion_batch_size"]==3

def test_verified_digest_detects_same_size_rewrite(tmp_path):
    p=tmp_path/"rgb";cache={}
    p.write_bytes(b"one");first=verified_digest(p,cache)
    assert verified_digest(p,cache)==first
    p.write_bytes(b"two")
    assert verified_digest(p,cache)!=first

def test_knowledge_journal_benchmark(tmp_path):
    """Reproduce old whole-table logging+replay vs row-delta commits.
    Synthetic CPU workload; no flaky wall-clock pass/fail threshold.
    """
    oldroot=tmp_path/"old";oldroot.mkdir()
    new=MapKnowledgeState(tmp_path/"new","bench",{},"sensor")
    seed=new.snapshot();seed["run_id"]="legacy"
    journal=oldroot/"events.jsonl";snap=oldroot/"snapshot.json"
    append_event(journal,{"kind":"genesis","state":seed})
    rows={};start=perf_counter()
    for i in range(100):
        # Legacy hot path: reread and apply all prior events, then append the
        # entire updated section, and write the entire current snapshot.
        history=[json.loads(line) for line in journal.read_bytes().splitlines()]
        state=history[0]["state"]
        for event in history[1:]:
            state.update(event["updates"]);state["revision"]=event["revision"]
        rows={**rows,str(i):{"payload":"x"*4096,"position":[i,0,0]}}
        append_event(journal,{"kind":"update","revision":i+1,"updates":{"entities":rows}})
        state.update(entities=rows,revision=i+1);atomic_json(snap,state)
    old_seconds=perf_counter()-start
    start=perf_counter();rows={}
    for i in range(100):
        rows={**rows,str(i):{"payload":"x"*4096,"position":[i,0,0]}}
        new.program_update(entities=rows)
    new.checkpoint()
    new_seconds=perf_counter()-start
    assert new.state["entities"]==state["entities"]
    assert MapKnowledgeState(new.root,"bench",{},"sensor").state==new.state
    assert new.performance["full_replays"]==1
    assert new.events.stat().st_size*10<journal.stat().st_size
    print("KNOWLEDGE_BENCHMARK",json.dumps({"updates":100,"old_seconds":round(old_seconds,3),
        "new_seconds":round(new_seconds,3),"old_bytes":journal.stat().st_size,
        "new_bytes":new.events.stat().st_size,"checkpoints":new.performance["checkpoints"],
        "old_full_replay_model":True}))
