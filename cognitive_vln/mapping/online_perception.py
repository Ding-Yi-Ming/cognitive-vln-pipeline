"""Bounded, task-time SAM + native MaskClustering tool.

Raw mask observations are kept separately from the provisional fused snapshot:
the existing MaskClustering expects one observation per raw row. Never use a
previous fused cluster as a new raw input. Global rebuild remains authoritative.
"""
from collections import Counter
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
        self.detector=None
        self.world=None
        self.admitted={}
        self.fused={}
        self.stats=Counter()

    def __enter__(self):return self
    def __exit__(self,*exc):
        if self.detector is not None:self.detector.close()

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
        permitted={"core":CORE_OBJECTS,"extended":DETAIL_OBJECTS,"full":BASE_OBJECTS}[request["vocabulary_tier"]]
        selected=request["requested_categories"] or list(permitted)
        actual=set(fixed_landmark_prompts())
        base=[c for c in selected if c in permitted and c in actual]
        return list(dict.fromkeys([*base,*[c for c in active_material_prompts(base) if c in actual]]))

    def _one(self,ref,classes):
        from ..sam31_detector import cached_sam_detection,IMAGE_SIZE
        from ..semantic.landmark_mapping import mark_fixed_proposals
        from ..pipeline.view_pipeline import admit_view
        from .build import load_depth
        evidence=self.store.state["evidence_index"][ref]
        if not all(evidence.get(k) for k in ("rgb_sha256","depth_sha256","camera_pose_world","camera_intrinsics")):
            raise ValueError("online SAM requires calibrated paired RGB-D")
        signature=digest({k:evidence[k] for k in ("rgb_sha256","depth_sha256","camera_pose_world","camera_intrinsics")})
        if signature in self.admitted:
            old=self.admitted[signature]
            if set(classes)<=set(old["classes"]):
                return {"status":"already_admitted","ref":ref,"canonical_ref":old["ref"]}
            return {"status":"needs_new_view","ref":ref,"canonical_ref":old["ref"]}
        self._start()
        from ..io import file_digest
        image=relpath(self.root,evidence["rgb_path"])
        depth=relpath(self.root,evidence["depth_path"])
        if file_digest(image)!=evidence["rgb_sha256"] or file_digest(depth)!=evidence["depth_sha256"]:
            raise ValueError("online RGB-D evidence changed")
        camera={**evidence["camera_pose_world"],**evidence["camera_intrinsics"]}
        req=detector_request(image,self.detector.meta["weights"],classes,
            imgsz=self.cfg["mapping"].get("detector_imgsz",IMAGE_SIZE),hybrid_auto_policy="never")
        response=cached_sam_detection(self.detector,req,self.root.parent/"sam31-view-cache",self.stats)
        accepted,excluded=sam31_mapping_detections(response,classes)
        accepted=mark_fixed_proposals(accepted)
        # Roll back raw world if admission raises midway.
        original=deepcopy(self.world.entities)
        counts=self.world.sam31_range_counts.copy()
        try:
            result,new_count=admit_view(self.world,accepted,ref,load_depth(depth),camera,image,source="sam31_rgbd")
        except Exception:
            self.world.entities=original
            self.world.sam31_range_counts=counts
            raise
        self.admitted[signature]={"ref":ref,"classes":classes}
        return {"status":"admitted","ref":ref,"classes":classes,
                "accepted_categories":result["accepted_categories"],"new_raw_masks":new_count,
                "range_rejected":len(result["rejected"]),"vocabulary_excluded":len(excluded)}

    def restore(self):
        """Replay only previously admitted requests, using the exact sensor cache."""
        if self.disabled:return
        for row in self.store.state["perception_results"]:
            for item in row.get("views",[]):
                if item["status"]=="admitted":
                    self._one(item["ref"],item["classes"])
        if self.world is not None:self._fuse()

    def _fuse(self):
        from ..pipeline.mask_graph_fusion import consolidate_mask_graph
        entities=deepcopy(self.world.entities)
        report=consolidate_mask_graph(entities,self.world.object_policy)
        self.fused=entities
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
            current={"status":"candidate","source":"sam31_maskclustering_online","category":row["category"],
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
        keys=[x.removeprefix("online:") for x in request["target_entity_ids"] if x.startswith("online:")]
        ids=[eid for eid in keys if eid in self.fused]
        if not ids:return {**result,"status":"no_reviewable_online_entities"},None
        # Reuse the established independent-review pipeline; close resident SAM
        # before loading Qwen. No change to its classifier/fusion thresholds.
        if self.detector is not None:
            detector_meta=deepcopy(self.detector.meta);self.detector.close();self.detector=None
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
            if key in rows and sorted(set(row.get("evidence_refs",[])))==rows[key]["evidence_refs"] and sorted(row.get("merged_entity_ids",[eid]))==rows[key]["raw_entity_ids"]:
                rows[key].update(category=row["category"],review_status="confirmed_by_review",requires_independent_review=False)
                confirmed.append(key)
        return {**result,"status":"reviewed" if confirmed else "unresolved","confirmed_online_ids":confirmed,
                "audit_path":str(dest/"labels"),"summary":audit},rows

    def execute(self,request,task,decision):
        started=perf_counter()
        result={"task":task,"decision":decision,"request":request,"views":[]}
        if self.disabled:
            return {**result,"status":"disabled"},None
        if request["tool"]=="entity_review":return self.review(request,task,decision)
        if request["tool"]!="sam":
            return {**result,"status":"pending_unimplemented_tool"},None
        classes=self._classes(request)
        if not classes:return {**result,"status":"no_eligible_geometry_prompts"},None
        before=dict(self.stats)
        for ref in request["frame_refs"]:
            try:result["views"].append(self._one(ref,classes))
            except Exception as error:
                result["views"].append({"status":"failed","ref":ref,"error":type(error).__name__,"reason":str(error)[:300]})
        result.update(status="observed" if any(v["status"] in {"admitted","already_admitted"} for v in result["views"]) else "unresolved",
                      seconds=round(perf_counter()-started,3),
                      cache_counts={k:v-before.get(k,0) for k,v in self.stats.items()})
        if self.world is None:return result,None
        if not any(v["status"]=="admitted" for v in result["views"]):return result,None
        # Existing MaskClustering/point fusion on a copy. Raw inputs remain
        # stable for later viewpoints and exact replay. Global geometry binding
        # and independent category review are deliberately not claimed here.
        try:report=self._fuse()
        except Exception as error:
            return {**result,"fusion_status":"failed","fusion_error":type(error).__name__},None
        result["fusion_status"]="provisional"
        result["fusion_counts"]={k:report.get(k) for k in ("before","after","merged_clusters","blocked_distinct_count")}
        rows=self._rows()
        return result,rows
