"""Bounded, task-time SAM + native MaskClustering tool.

Raw mask observations are kept separately from the provisional fused snapshot:
the existing MaskClustering expects one observation per raw row. Never use a
previous fused cluster as a new raw input. Global rebuild remains authoritative.
"""
from collections import Counter
from concurrent.futures import Future,ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from ..io import relpath
from ..semantic.map_knowledge_state import digest
from .object_vocabulary import BASE_OBJECTS,CORE_OBJECTS,DETAIL_OBJECTS,detector_request,sam31_mapping_detections

class OnlinePerception:
    def __init__(self,cfg,root,store,*,disabled=False):
        self.cfg=cfg
        self.root=Path(root)
        self.store=store
        self.disabled=disabled
        self.defer_instance_fusion=bool(cfg.get("perception",{}).get("defer_instance_fusion",False))
        self.detector=None
        self.world=None
        self.admitted={}
        self.fused={}
        self.stats=Counter()
        self._verified_files={}
        self._projection_cache={}
        self._world_keys=[]
        self._fusion_report=None
        self._fusion_key=None
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="online-perception")
        from .processing_ledger import ProcessingLedger
        self.ledger=ProcessingLedger(store.root)

    def __enter__(self):return self
    def __exit__(self,*exc):
        # Never close a detector in use; only queued, unstarted work may cancel.
        self.executor.shutdown(wait=True,cancel_futures=bool(exc[0]))
        if self.detector is not None:self.detector.close()

    def submit(self,request,task,decision):
        return self.executor.submit(self.execute,request,task,decision)

    def submit_sam_batch(self,requests,task,decision):
        """One fusion for a contiguous same-decision SAM wave, while each
        request retains its individual durable detection/result identity."""
        if not requests or any(r.get("tool")!="sam" for r in requests):
            raise ValueError("SAM batch requires SAM requests")
        if len(requests)==1:return [self.submit(requests[0],task,decision)]
        children=[Future() for _ in requests]
        def work():
            try:results=self.execute_sam_batch(requests,task,decision)
            except BaseException as error:
                for future in children:future.set_exception(error)
            else:
                for future,result in zip(children,results):future.set_result(result)
        parent=self.executor.submit(work)
        def propagate_cancel(future):
            if future.cancelled():
                for child in children:child.cancel()
        parent.add_done_callback(propagate_cancel)
        return children

    def execute_sam_batch(self,requests,task,decision):
        started=perf_counter()
        results=[]
        for request in requests:
            try:result,_=self.execute(request,task,decision,defer_fusion=True)
            except Exception as error:
                result={"task":task,"decision":decision,"request":request,"status":"failed",
                        "views":[],"error":type(error).__name__,"reason":str(error)[:300]}
            results.append(result)
        # Never change detector categories, per-photo budgets or raw masks.
        # Commit a single fused snapshot after the whole measurement wave.
        eligible=[i for i,result in enumerate(results) if any(v.get("status") in {"admitted","already_admitted"} for v in result.get("views",[]))]
        rows=None
        if getattr(self,"defer_instance_fusion",False):
            return [(result,None) for result in results]
        if eligible and self.ledger.replay_inputs("online"):
            last=eligible[-1]
            before=dict(self.stats);prior=self._fusion_key
            try:
                report=self._fuse()
                if self._fusion_key!=prior:rows=self._rows()
            except Exception as error:
                for i in eligible:
                    results[i].update(status="partial",fusion_status="failed_retryable",
                                      fusion_error=type(error).__name__)
            else:
                for i in eligible:results[i]["fusion_status"]="provisional"
                results[last]["fusion_counts"]={k:report.get(k) for k in ("before","after","merged_clusters","blocked_distinct_count")}
                results[last]["fusion_performance"]={k:v-before.get(k,0) for k,v in self.stats.items() if v!=before.get(k,0)}
            results[last]["fusion_batch_size"]=len(requests)
            results[last]["fusion_seconds"]=max(0.,round(perf_counter()-started-sum(r.get("seconds",0.) for r in results),3))
            return [(result,rows if i==last else None) for i,result in enumerate(results)]
        return [(result,None) for result in results]

    def _start(self):
        from ..pipeline.world import World
        from ..sam31_detector import open_detector
        from ..semantic.landmark_mapping import configure_fixed_landmark_mapping
        mapping=deepcopy(self.cfg["mapping"])
        configure_fixed_landmark_mapping(mapping)
        if self.world is None:self.world=World(self.cfg["scene"],mapping,self.cfg["sensors"])
        if self.detector is None:self.detector=open_detector(mapping,self.root/"online-sam31.log",directed_only=True)

    def _classes(self,request):
        from ..semantic.landmark_mapping import fixed_landmark_prompts
        from ..pipeline.material_risk import active_material_prompts
        from .landmark_discovery import normalize_detection_category,online_detection_category
        selected=request["requested_categories"]
        actual=set(fixed_landmark_prompts(include_attribute_only=True))
        base=list(dict.fromkeys(c for label in selected if (c:=normalize_detection_category(label)) in actual))
        directed=[c for label in request.get("directed_landmark_categories",[]) if (c:=online_detection_category(label)) in selected and c not in actual]
        return list(dict.fromkeys([*base,*directed,*[c for c in active_material_prompts(base) if c in actual]]))

    def _one(self,ref,classes):
        from ..sam31_detector import cached_sam_detection,IMAGE_SIZE
        from .processing_ledger import sensor_record,detector_identity
        from ..semantic.verified_artifacts import verified_digest
        evidence=self.store.state["evidence_index"][ref]
        if evidence.get("source")=="matterport3d_original_rgbd":
            raise ValueError("historical photographs are not online robot evidence")
        if not all(evidence.get(k) for k in ("rgb_sha256","depth_sha256","camera_pose_world","camera_intrinsics")):
            raise ValueError("online SAM requires calibrated paired RGB-D")
        canonical=evidence.get("canonical_ref") or ref
        image=relpath(self.root,evidence["rgb_path"])
        depth=relpath(self.root,evidence["depth_path"])
        if verified_digest(image,self._verified_files)!=evidence["rgb_sha256"] or verified_digest(depth,self._verified_files)!=evidence["depth_sha256"]:
            raise ValueError("online RGB-D evidence changed")
        camera={**evidence["camera_pose_world"],**evidence["camera_intrinsics"]}
        record=sensor_record(evidence["source"],evidence["rgb_path"],evidence["depth_path"],
                             evidence["rgb_sha256"],evidence["depth_sha256"],camera)
        eid,aid=self.ledger.register(canonical,record,image,stage="online")
        self._start()
        req=detector_request(image,self.detector.meta["weights"],classes,
            imgsz=self.cfg["mapping"].get("detector_imgsz",IMAGE_SIZE),hybrid_auto_policy="never")
        did=detector_identity(self.detector.meta,req)
        missing,responses=self.ledger.detect(eid,aid,did,classes,"online",lambda categories:
            cached_sam_detection(self.detector,{**req,"classes":categories},self.root.parent/"sam31-view-cache",self.stats))
        result={"status":"admitted" if missing else "already_admitted","ref":ref,
                "canonical_ref":canonical,"evidence_id":eid,"artifact_id":aid,
                "detector_fingerprint":did,
                "category_status":{c:row["status"] for c,row in self.ledger.statuses(eid,aid,did,classes).items()},
                "classes":classes,"executed_categories":missing,"skipped_categories":len(classes)-len(missing),
                "raw_batches":len(responses),"photo_status":self.ledger.photo_status(eid)}
        if self.defer_instance_fusion:
            # Detection is already durable; optional coarse localization must
            # not mark a successful native detection as failed.
            try:
                from .processing_ledger import combine_responses
                from .build import load_depth
                from .deferred_objects import coarse_observations
                t=perf_counter()
                from .observation_index import ObservationIndex
                if not hasattr(self,"_observation_index"):self._observation_index=ObservationIndex()
                state=self.store.state
                points=self._observation_index.sync(state)
                result["coarse_observations"]=coarse_observations(
                    state,canonical,combine_responses(responses,eid=eid,aid=aid,did=did),load_depth(depth),camera,point_index=points)
                self.stats["coarse_localization_seconds"]+=perf_counter()-t
            except Exception as error:
                result["coarse_localization_error"]=type(error).__name__
        return result

    def restore(self):
        """Read durable native observations without running the detector."""
        if self.disabled:return
        if self.defer_instance_fusion:return {"status":"raw_observations_retained"}
        if self.ledger.replay_inputs("online"):
            try:self._fuse()
            except Exception:
                # _fuse records retryable failure; collection can continue,
                # and the offline pass independently replays committed masks.
                return {"status":"failed_retryable","raw_mask_count":len(self.ledger.raw_masks())}
        return {"status":"restored"}

    def _replay_world(self):
        """Reuse exact per-view admission results, and append unchanged prefixes.

        A new category or GPT point can change same-view suppression/area
        admission. Invalidate that complete view, not only its newest mask.
        Reconstruct the original raw entity order if any earlier view changes.
        """
        from ..pipeline.world import World
        from ..semantic.landmark_mapping import configure_fixed_landmark_mapping,fixed_landmark_prompts
        from ..pipeline.view_pipeline import admit_view
        from .build import load_depth
        from .processing_ledger import combine_responses
        from .landmark_measurement import directed_mapping_proposals,directed_points_index
        from ..semantic.verified_artifacts import verified_digest
        from .landmark_measurement import canonical_ref
        mapping=deepcopy(self.cfg["mapping"]);configure_fixed_landmark_mapping(mapping)
        state=self.store.state
        point_index=directed_points_index(state)
        categories=self.ledger.online_categories_by_evidence()
        entries=self.ledger.replay_inputs("online")
        seen=set();keys=[];prepared=[]
        for entry in entries:
            eid,aid,did=entry["evidence"],entry["artifact"],entry["detector"]
            if eid in seen:raise ValueError("online evidence has incompatible artifact/model revisions")
            seen.add(eid)
            record=entry["record"];ref=record["ref"]
            image=Path(entry["path"]);depth=relpath(self.root,record["depth_path"])
            if verified_digest(image,self._verified_files)!=entry["sha"] or verified_digest(depth,self._verified_files)!=record["depth_sha256"]:
                raise ValueError("stored raw mask RGB-D artifact changed")
            directed=categories.get(eid,[])
            relevant={c:p for c,p in point_index.get(canonical_ref(ref,state.get("evidence_index",{})),{}).items() if c in directed}
            key=digest([eid,aid,did,entry["batch_ids"],entry["batch_count"],record,sorted(directed),relevant])
            keys.append(key);prepared.append((key,entry,image,depth,directed))
        if self.world is not None and keys==self._world_keys:return False
        append=self.world is not None and keys[:len(self._world_keys)]==self._world_keys
        world=self.world if append else World(self.cfg["scene"],mapping,self.cfg["sensors"])
        offset=len(self._world_keys) if append else 0
        class ProjectionWorld(World):
            # World.detect performs the exact original geometry math. Record
            # its entity calls so reconstruction preserves global ordering,
            # including non-landmark association and same-view distinctions.
            def __init__(self,*args):
                super().__init__(*args);self.calls=[]
            def entity(self,*args,**kwargs):
                self.calls.append((args,kwargs))
                return super().entity(*args,**kwargs)
        try:
            for key,entry,image,depth,directed in prepared[offset:]:
                eid,aid,did=entry["evidence"],entry["artifact"],entry["detector"]
                cached=self._projection_cache.get(eid)
                if cached is not None and cached[0]==key:
                    calls,counts,raw_keys=cached[1:]
                    self.stats["projection_cache_hits"]+=1
                else:
                    started=perf_counter()
                    record=entry["record"];ref=record["ref"]
                    response=combine_responses(self.ledger.responses(eid,aid,did),eid=eid,aid=aid,did=did)
                    accepted,_=directed_mapping_proposals(response,fixed_landmark_prompts(include_attribute_only=True),
                        directed,state,ref,point_index=point_index)
                    projection=ProjectionWorld(self.cfg["scene"],mapping,self.cfg["sensors"])
                    admit_view(projection,accepted,ref,load_depth(depth),record["camera"],image,source="sam31_rgbd",calibrated=True)
                    calls=projection.calls;counts=projection.sam31_range_counts
                    raw_keys=getattr(projection,"_admitted_raw_masks",set())
                    self._projection_cache[eid]=(key,calls,counts,raw_keys)
                    self.stats["projected_views"]+=1
                    self.stats["projection_seconds"]+=perf_counter()-started
                for args,kwargs in calls:
                    ident=world.entity(*args,**kwargs)
                    attributes=kwargs.get("attributes") or {}
                    if attributes.get("localization_mode"):world.entities[ident]["localization_mode"]=attributes["localization_mode"]
                world.sam31_range_counts.update(counts)
                if not hasattr(world,"_admitted_raw_masks"):world._admitted_raw_masks=set()
                world._admitted_raw_masks.update(raw_keys)
        except BaseException:
            # A partially appended in-memory world must never be reused.
            self.world=None;self._world_keys=[];raise
        self.world=world;self._world_keys=keys
        self._projection_cache={eid:v for eid,v in self._projection_cache.items() if eid in seen}
        self.stats["raw_world_appends" if append else "raw_world_rebuilds"]+=1
        return True

    def _fuse(self):
        from ..pipeline.mask_graph_fusion import consolidate_mask_graph
        from .processing_ledger import identity
        manifest=self.ledger.detection_manifest()
        started=perf_counter()
        try:
            changed=self._replay_world()
            # Include semantic admission in cache identity; detector manifest
            # alone cannot distinguish a newly point-backed small mask.
            key=identity(["online",manifest,self._world_keys])
            if not changed and self._fusion_key==key and self._fusion_report is not None:
                self.stats["fusion_cache_hits"]+=1
                return self._fusion_report
            self.ledger.record_stage("fusion",key,"running",{"source":"online","manifest":manifest})
            graph_start=perf_counter()
            entities=deepcopy(self.world.entities)
            report=consolidate_mask_graph(entities,self.world.object_policy)
            graph_seconds=perf_counter()-graph_start
            self.stats["graph_fusion_seconds"]+=graph_seconds
        except Exception as error:
            self.fused={};self._fusion_key=None;self._fusion_report=None
            key=identity(["online",manifest,self._world_keys])
            self.ledger.record_stage("fusion",key,"failed_retryable",{"source":"online","manifest":manifest,"error":str(error)[:500],"seconds":perf_counter()-started})
            raise
        self.fused=entities;self._fusion_key=key;self._fusion_report=report
        self.ledger.record_stage("fusion",key,"succeeded",{"source":"online","manifest":manifest,"count":len(entities),
            "seconds":perf_counter()-started,"graph_seconds":graph_seconds,"performance":dict(self.stats)})
        return report

    def _rows(self):
        rows={}
        for eid,row in self.fused.items():
            lineage=sorted(row.get("merged_entity_ids",[eid]));refs=sorted(set(row["evidence_refs"]))
            from ..semantic.instance_lineage import observation_keys
            mask_keys=observation_keys(row)
            signature=digest({"lineage":lineage,"evidence":refs,"mask_observation_keys":mask_keys})
            key="online:"+eid
            prior=self.store.state["online_instances"].get(key,{})
            from ..semantic.online_identity import mask_evidence
            masks=mask_evidence(row)
            current={"status":"candidate","source":"sam31_maskclustering_online","category":row["category"],
                "mask_evidence":masks,"detector_hints":sorted({label for values in masks.values() for m in values for label in m["hints"]}),
                "position":row["position"],"evidence_refs":refs,"raw_entity_ids":lineage,"signature":signature,"mask_observation_keys":mask_keys,
                "requires_independent_review":True,"association_status":"ambiguous" if row.get("fusion_geometry_review_required") else "provisional"}
            if prior.get("signature")==signature and prior.get("review_status")=="confirmed_by_review":
                current.update(category=prior["category"],review_status=prior["review_status"],requires_independent_review=False)
            rows[key]=current
        return rows

    def review(self,request,task,decision):
        from types import SimpleNamespace
        from ..semantic.instance_labeler import freeze_instances,label_world
        result={"task":task,"decision":decision,"request":request,"views":[]}
        if self.defer_instance_fusion:
            return {**result,"status":"deferred_until_final_fusion"},None
        keys=[x.removeprefix("online:") for x in request["target_entity_ids"] if x.startswith("online:")]
        ids=[eid for eid in keys if eid in self.fused]
        if not ids:return {**result,"status":"no_reviewable_online_entities"},None
        # Reuse the established independent-review pipeline; close resident SAM
        # before loading Qwen. No change to its classifier/fusion thresholds.
        if self.detector is not None:
            detector_meta=deepcopy(self.detector.meta)
            detector=self.detector;self.detector=None
            detector.close()
        else:detector_meta={}
        selected={eid:deepcopy(self.fused[eid]) for eid in ids}
        identity={"scene":self.cfg["scene"],"online_instance_digest":digest({k:sorted(v["evidence_refs"]) for k,v in selected.items()})}
        dest=self.root/"online-review"/digest({"decision":decision,"ids":ids})[:20]
        def image_for(ref):return relpath(self.root,self.store.state["evidence_index"][ref]["rgb_path"])
        from ..semantic.landmark_mapping import FIXED_DETECTION_PROTOCOL,fixed_landmark_prompts
        metadata={"detector":{**detector_meta,"landmark_detection_protocol":FIXED_DETECTION_PROTOCOL},
                  "refs":sorted({ref for row in selected.values() for ref in row["evidence_refs"]}),
                  "object_policy":self.world.object_policy,"prompt_classes":fixed_landmark_prompts()}
        frozen=freeze_instances(selected,image_for,dest,self.cfg,identity=identity,metadata=metadata)
        holder=SimpleNamespace(entities=selected)
        audit=label_world(holder,frozen,dest/"labels",self.cfg,identity=identity)
        rows=self._rows()
        confirmed=[]
        for eid,row in holder.entities.items():
            key="online:"+eid
            from ..semantic.instance_lineage import observation_keys
            if key in rows and sorted(set(row.get("evidence_refs",[])))==rows[key]["evidence_refs"] and sorted(row.get("merged_entity_ids",[eid]))==rows[key]["raw_entity_ids"] and observation_keys(row)==rows[key]["mask_observation_keys"] and (row.get("vlm_annotation") or {}).get("status")=="confirmed":
                rows[key].update(category=row["category"],review_status="confirmed_by_review",requires_independent_review=False)
                confirmed.append(key)
        return {**result,"status":"reviewed" if len(confirmed)==len(selected) else "partial" if confirmed else "unresolved","confirmed_online_ids":confirmed,
                "audit_path":str(dest/"labels"),"summary":audit},rows

    def execute(self,request,task,decision,*,defer_fusion=False):
        started=perf_counter()
        result={"task":task,"decision":decision,"request":request,"views":[]}
        if self.disabled:
            return {**result,"status":"disabled"},None
        if request["tool"]=="entity_review":return self.review(request,task,decision)
        if request["tool"] in {"spatial_understanding","portal_verification"}:
            from .online_spatial_verification import verify_online_spatial
            return {**result,**verify_online_spatial(self.store.state,request,self.root,self.cfg)},None
        if request["tool"]!="sam":
            raise ValueError("unknown online perception tool")
        classes=self._classes(request)
        from .landmark_discovery import normalize_detection_category
        from ..semantic.landmark_mapping import fixed_landmark_prompts
        permitted=set(fixed_landmark_prompts(include_attribute_only=True))
        from .landmark_discovery import online_detection_category
        directed=set(request.get("directed_landmark_categories",[]))
        result["unsupported_categories"]=[label for label in request["requested_categories"] if normalize_detection_category(label) not in permitted and not (label in directed and online_detection_category(label) in classes)]
        if not classes:return {**result,"status":"unsupported_open_vocab"},None
        before=dict(self.stats)
        for ref in request["frame_refs"]:
            try:result["views"].append(self._one(ref,classes))
            except Exception as error:
                result["views"].append({"status":"failed","ref":ref,"error":type(error).__name__,"reason":str(error)[:300]})
        successes=sum(v["status"] in {"admitted","already_admitted"} for v in result["views"])
        result.update(status="observed" if successes and successes==len(result["views"]) and not result["unsupported_categories"] else "partial" if successes else "unresolved",
                      seconds=round(perf_counter()-started,3),
                      cache_counts={k:v-before.get(k,0) for k,v in self.stats.items()})
        if getattr(self,"defer_instance_fusion",False):
            result["fusion_status"]="deferred_until_final_build"
            return result,None
        if defer_fusion:return result,None
        if not self.ledger.replay_inputs("online"):return result,None
        prior_fusion_key=self._fusion_key
        # Existing MaskClustering/point fusion on a copy. Raw inputs remain
        # stable for later viewpoints and exact replay. Global geometry binding
        # and independent category review are deliberately not claimed here.
        try:report=self._fuse()
        except Exception as error:
            return {**result,"status":"partial" if successes else "unresolved","fusion_status":"failed_retryable",
                    "fusion_error":type(error).__name__,"raw_mask_count":len(self.ledger.raw_masks())},None
        result["fusion_status"]="provisional"
        result["fusion_seconds"]=max(0.,round(perf_counter()-started-result["seconds"],3))
        result["fusion_performance"]={k:v-before.get(k,0) for k,v in self.stats.items() if v!=before.get(k,0)}
        if prior_fusion_key==self._fusion_key:return result,None
        result["fusion_counts"]={k:report.get(k) for k in ("before","after","merged_clusters","blocked_distinct_count")}
        rows=self._rows()
        return result,rows
