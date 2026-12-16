"""Rank existing identity hypotheses against the RGB views actually offered.

Reuse the existing OpenMask3D-derived inverse camera transform. A projected
centroid and depth compatibility are retrieval hints, not semantic or physical
confirmation. No extra RGB attachment, detector invocation or GPT call.
"""
from math import dist,isfinite
import numpy as np
from ..pipeline.instance_view_geometry import world_to_camera
from ..semantic.evidence_registry import valid_pose

def xyz(value):
    if isinstance(value,(list,tuple)) and len(value)==3 and all(type(v) in (int,float) and isfinite(v) for v in value):
        return value
    return None

def camera(row):
    pose=valid_pose(row.get("camera_pose_world"))
    k=row.get("camera_intrinsics") or {}
    if not pose or not all(type(k.get(x)) in (int,float) and isfinite(k[x]) for x in ("fx","fy","cx","cy","width","height")):return None
    if min(k["fx"],k["fy"],k["width"],k["height"])<=0:return None
    return {**pose,**k}

class ViewPriority:
    """0=current registered observation; 1=depth-compatible projection;
    2=in-frustum without usable depth; 3=similar previous viewing station;
    4=no positive view evidence. Smaller is preferred.
    """
    def __init__(self,state,current_refs,root=None):
        self.state=state
        self.evidence=state.get("evidence_index",{})
        self.current=set(current_refs)
        self.views=[]
        self.cache={}
        self.observation_cache={}
        for ref in sorted(self.current):
            row=self.evidence[ref]
            cam=camera(row)
            if cam is None:continue
            depth=None
            if root is not None and row.get("depth_path") and row.get("depth_sha256"):
                try:
                    from ..io import relpath,file_digest
                    path=relpath(root,row["depth_path"])
                    if file_digest(path)==row["depth_sha256"]:
                        value=np.load(path,allow_pickle=False)
                        if isinstance(value,np.lib.npyio.NpzFile):
                            with value as data:depth=np.asarray(data["depth"]).squeeze()
                        else:depth=np.asarray(value).squeeze()
                        if depth.shape!=(int(cam["height"]),int(cam["width"])):depth=None
                except (OSError,ValueError,KeyError,TypeError):depth=None
            self.views.append((cam,depth))
        self.current_ids={self.evidence[r].get("evidence_id",r) for r in self.current}

    def position_priority(self,position):
        if xyz(position) is None or not self.views:return 4
        key=tuple(position)
        if key in self.cache:return self.cache[key]
        score=4
        for cam,depth in self.views:
            x,y,z=world_to_camera([position],cam)[0];z=-z
            if z<=0.05:continue
            u=int(round(cam["fx"]*x/z+cam["cx"]))
            v=int(round(cam["cy"]-cam["fy"]*y/z))
            if not (0<=u<cam["width"] and 0<=v<cam["height"]):continue
            if depth is None:
                score=min(score,2);continue
            values=depth[max(0,v-2):v+3,max(0,u-2):u+3]
            valid=values[np.isfinite(values)&(values>0)]
            if not valid.size:
                score=min(score,2);continue
            # A centroid can lie inside a large object. Allow modest depth
            # disagreement, but don't prioritize points far behind a wall.
            # This is not the surface-level visibility verifier.
            if float(np.max(valid))+0.5>=z:score=min(score,1)
        self.cache[key]=score
        return score

    def observation_priority(self,refs):
        score=4
        for ref in refs:
            if ref in self.observation_cache:
                score=min(score,self.observation_cache[ref]);continue
            row=self.evidence.get(ref,{})
            value=4
            if ref in self.current or (row.get("evidence_id") and row["evidence_id"] in self.current_ids):
                value=0
            else:
                old=camera(row)
                if old is not None:
                    # Similar camera stations/heading imply possible common
                    # visibility, never identity or ownership.
                    for cam,_ in self.views:
                        if dist(old["position"],cam["position"])>2.0:continue
                        q=np.asarray(old["rotation_xyzw"]);q2=np.asarray(cam["rotation_xyzw"])
                        if abs(float(np.dot(q,q2)))>=0.9238795:value=3;break
            self.observation_cache[ref]=value
            score=min(score,value)
        return score

    def row_priority(self,row,refs):
        position=row.get("position")
        scores=[self.position_priority(position)]
        for field in ("matched_entity_id","canonical_entity_id"):
            ident=row.get(field)
            linked=self.state.get("online_instances",{}).get(ident) or self.state.get("entities",{}).get(ident) or {}
            scores.append(self.position_priority(linked.get("position")))
        observed=self.observation_priority(refs)
        # Measured location is stronger than similarity to an old viewpoint.
        # A historical station is only a fallback for unlocalized objects.
        has_position=xyz(position) is not None or any(xyz((self.state.get("online_instances",{}).get(row.get(k)) or self.state.get("entities",{}).get(row.get(k)) or {}).get("position")) is not None for k in ("matched_entity_id","canonical_entity_id"))
        return min([*scores,observed if observed==0 or not has_position else 4])

    def region_priorities(self,owner):
        result={}
        for section in ("working_landmarks","online_instances","entities"):
            for row in self.state.get(section,{}).values():
                rid=owner(self.state,row)
                if rid is not None:
                    score=self.row_priority(row,row.get("evidence_refs",[]))
                    result[rid]=min(result.get(rid,4),score)
        for section in ("working_portals","portals"):
            for row in self.state.get(section,{}).values():
                score=self.row_priority(row,row.get("evidence_refs",[]))
                for rid in row.get("candidate_region_ids",[]) or row.get("connections",[]):
                    result[rid]=min(result.get(rid,4),score)
        return result
