"""Validated, non-executable capture checkpoint.

The raw sensor archive remains the authority. A stale/missing/corrupt
checkpoint falls back to replay; a valid one avoids doing geometry twice.
"""
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ..io import file_digest, relpath
from .range_observations import EVIDENCE_PROTOCOL, make_fusion

VERSION="incremental_fusion_v6_joint_black_zero_water_votes"
NAME="fusion_checkpoint.json.gz"


def encode(value):
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return ["array",encode(value.tolist())]
    if isinstance(value,dict):
        return ["dict",[[encode(k),encode(v)] for k,v in value.items()]]
    if isinstance(value,(list,tuple,set)):
        return [type(value).__name__,[encode(v) for v in value]]
    return value


def decode(value):
    if not isinstance(value,list):
        return value
    tag,data=value
    if tag=="dict":
        return {decode(k):decode(v) for k,v in data}
    if tag=="array":
        return np.asarray(decode(data))
    if tag in {"list","tuple","set"}:
        return {"list":list,"tuple":tuple,"set":set}[tag](decode(v) for v in data)
    raise ValueError("invalid fusion checkpoint value")


def validate_aliases(frames):
    """Only exact earlier same-episode acquisitions can substitute evidence."""
    seen={}
    for frame in frames:
        source=frame.get("geometry_reused_from")
        if source is not None:
            original=seen.get(source)
            if (not original or original.get("geometry_reused_from")
                or any(frame.get(k)!=original.get(k) for k in
                       ("pose","episode_id","views","range_observations"))
                or frame.get("boundary_marks") or frame.get("black_void_regions")):
                raise ValueError("invalid reused sensor frame")
        if frame["id"] in seen:
            raise ValueError("duplicate sensor frame id")
        seen[frame["id"]]=frame


def geometry_settings(cfg):
    m,s=cfg["mapping"],cfg["sensors"]
    return [m["cell_m"],s["radius_m"],m["safety_margin_m"],
            m["max_depth_m"],s.get("agent_height_m",1.5)]


def geometry_files(frames):
    names=set()
    for f in frames:
        names.update(v["depth"] for v in f["views"].values())
        names.update(v["points"] for v in f.get("range_observations",[]))
    return sorted(names)


def binding(root,cfg,scene_identity):
    return {"version":VERSION,"protocol":EVIDENCE_PROTOCOL,
            "scene_identity":scene_identity,"settings":geometry_settings(cfg),
            "frames_sha256":file_digest(root/"frames.json"),
            "traces_sha256":file_digest(root/"teacher_trajectories.jsonl")}


def payload(fusion):
    floors=[]
    for row in fusion.floors:
        floors.append({**row,"missing_ground":{k:v for k,v in vars(row["missing_ground"]).items()
                                                if k not in {"cell","max_depth"}}})
    return encode({"floors":floors,"columns":{k:set(v) for k,v in fusion.elevation.columns.items()},
                   "votes":fusion.hazards.votes,"confirmed":fusion.hazards._confirmed,
                   "strong_water_votes":fusion.hazards.strong_water_votes,
                   "reviewed_water_confirmations":fusion.hazards.reviewed_water_confirmations,
                   "observations":fusion.hazards.observations,
                   "rejected":fusion.hazards.rejected,"hit_repairs":fusion.hit_repairs,
                   "repair_history":fusion.repair_history})


def restore_payload(cfg,data):
    state=decode(data)
    fusion=make_fusion(cfg)
    for saved in state["floors"]:
        row=fusion.floor(saved["y"])
        if row["id"]!=saved["id"]:
            raise ValueError("invalid layer in fusion checkpoint")
        for key in ("ray","hit","floor","drop","lidar_hit"):
            row[key]=Counter(saved[key])
        for key in ("collision","walk","walk_links","walk_points","cross_links"):
            row[key]=saved[key]
        row["ground_heights"]=defaultdict(list,saved["ground_heights"])
        missing=row["missing_ground"]
        for key in ("first","confirmed"):
            setattr(missing,key,saved["missing_ground"][key])
        for key in ("contour","region","ground_anchors"):
            setattr(missing,key,defaultdict(set,saved["missing_ground"][key]))
    fusion.elevation.columns=defaultdict(set,state["columns"])
    for layer,categories in state["votes"].items():
        for category,cells in categories.items():
            fusion.hazards.votes[layer][category].update(cells)
    for layer,categories in state["confirmed"].items():
        fusion.hazards._confirmed[layer].update(categories)
    fusion.hazards.strong_water_votes=state["strong_water_votes"]
    fusion.hazards.reviewed_water_confirmations=state["reviewed_water_confirmations"]
    fusion.hazards.observations=state["observations"]
    fusion.hazards.rejected=state["rejected"]
    fusion.hit_repairs=defaultdict(dict,state["hit_repairs"])
    fusion.repair_history=state["repair_history"]
    return fusion


def save_checkpoint(root,cfg,scene_identity,frames,fusion,hash_cache=None):
    root=Path(root)
    validate_aliases(frames)
    cache={} if hash_cache is None else hash_cache
    files={}
    for name in geometry_files(frames):
        p=relpath(root,name); stat=p.stat()
        signature=(stat.st_size,stat.st_mtime_ns)
        old=cache.get(name)
        if old is None or old[0]!=signature:
            old=(signature,file_digest(p));cache[name]=old
        files[name]=old[1]
    data={"binding":binding(root,cfg,scene_identity),"geometry_files":files,
          "fusion":payload(fusion)}
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as temp:
        path=Path(temp.name)
    try:
        with gzip.open(path,"wt",encoding="utf-8",compresslevel=1) as stream:
            json.dump(data,stream,separators=(",",":"),allow_nan=False)
        os.replace(path,root/NAME)
    finally:
        path.unlink(missing_ok=True)


def load_checkpoint(root,cfg,scene_identity,frames):
    root=Path(root)
    if not (root/NAME).is_file():
        return None
    try:
        validate_aliases(frames)
        with gzip.open(root/NAME,"rt",encoding="utf-8") as stream:
            data=json.load(stream)
        if data["binding"]!=binding(root,cfg,scene_identity):
            return None
        names=geometry_files(frames)
        if set(names)!=set(data["geometry_files"]):
            return None
        # Verify archived evidence, not timestamps alone; this is sequential
        # compressed-file IO, much cheaper than decoding and fusing all rays.
        if any(file_digest(relpath(root,name))!=data["geometry_files"][name] for name in names):
            return None
        return restore_payload(cfg,data["fusion"])
    except (OSError,EOFError,ValueError,KeyError,TypeError,OverflowError,AttributeError):
        return None
