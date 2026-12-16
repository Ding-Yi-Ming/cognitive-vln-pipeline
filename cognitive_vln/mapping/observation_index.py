"""Reference and request lookup caches over immutable knowledge revisions."""
from collections import defaultdict
from .landmark_measurement import canonical_ref

class ObservationIndex:
    def __init__(self):
        self.rows={}
        self.evidence=None
        self.points=defaultdict(dict)
        self.refs=defaultdict(set)
        self.reverse={}
        self.source_refs=set()
    def sync(self,state):
        index=state.get("evidence_index",{})
        rows=state.get("working_landmarks",{})
        if self.evidence is not None and index is not self.evidence and any(
                canonical_ref(r,index)!=canonical_ref(r,self.evidence) for r in self.source_refs):
            self.rows.clear();self.points.clear();self.refs.clear();self.reverse.clear();self.source_refs.clear()
        self.evidence=index
        for lid,old in list(self.rows.items()):
            if rows.get(lid) is old:continue
            refs,keys=self.reverse.pop(lid)
            for ref in refs:self.refs[ref].discard(lid)
            for ref,source in keys:self.points[ref].pop((lid,source),None)
            del self.rows[lid]
        for lid,row in rows.items():
            if self.rows.get(lid) is row:continue
            refs={canonical_ref(r,index) for r in row.get("evidence_refs",[])}
            self.source_refs.update(row.get("evidence_refs",[]))
            keys=[]
            for ref in refs:self.refs[ref].add(lid)
            if row.get("semantic_status")=="gpt_assessed" and row.get("detector_category"):
                for source,p in row.get("image_points",{}).items():
                    self.source_refs.add(source)
                    ref=canonical_ref(source,index)
                    keys.append((ref,source))
                    self.points[ref][lid,source]=(lid,source,p,row["detector_category"])
            self.reverse[lid]=(refs,keys);self.rows[lid]=row
        return self
    def candidates(self,result,state):
        index=state.get("evidence_index",{})
        ids=set()
        for view in result.get("views",[]):
            ids.update(self.refs.get(canonical_ref(view.get("ref"),index),()))
            ids.update(view.get("coarse_observations",{}))
        return ids

class PerceptionHistory:
    def __init__(self):
        self.results=None;self.decisions=None;self.by_id={};self.counts={}
        self.plans={};self.decision_rows={}
        self.pending_jobs={}
    def sync(self,state):
        results=state.get("perception_results",[])
        if results is not self.results:
            old=self.results
            if old is None or len(results)<len(old) or any(a is not b for a,b in zip(old,results)):
                self.by_id={};self.counts={};start=0
                self.decisions=None
            else:start=len(old)
            for row in results[start:]:
                ident=row.get("request_id")
                self.by_id[ident]=row
                self.pending_jobs.pop(ident,None)
                req=row.get("request",{})
                if not req.get("required_landmark_measurement"):
                    k=(row.get("task"),req.get("tool"))
                    self.counts[k]=self.counts.get(k,0)+1
            self.results=results
        decisions=state.get("joint_decisions",{})
        if decisions is not self.decisions:
            if self.decisions is None:
                self.plans={};self.decision_rows={};self.pending_jobs={}
            for k in list(self.plans):
                if k not in decisions:
                    for job in self.plans.pop(k):self.pending_jobs.pop(job["request_id"],None)
                    self.decision_rows.pop(k,None)
            for k,d in decisions.items():
                if self.decision_rows.get(k) is d:continue
                for job in self.plans.get(k,()):self.pending_jobs.pop(job["request_id"],None)
                plan=tuple(d.get("perception_plan",[]))
                self.plans[k]=plan;self.decision_rows[k]=d
                for i,job in enumerate(plan):
                    if job["request_id"] not in self.by_id:self.pending_jobs[job["request_id"]]=(k,i,job)
            self.decisions=decisions
            self.order={k:i for i,k in enumerate(decisions)}
        return self
    def pending(self):
        for key,_,job in sorted(self.pending_jobs.values(),key=lambda x:(self.order[x[0]],x[1])):
            yield key,job
