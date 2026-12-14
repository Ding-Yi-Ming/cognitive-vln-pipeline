"""Photo-grounded confirmation of GPT-located entrances on a frozen map.

Only GPT decides which space entrances exist. Image selection supplies evidence,
never a geometric veto. Unresolved discoveries are retained separately.
"""
from collections import defaultdict
from pathlib import Path

from ..io import write_json
from ..pipeline.teacher import TeacherError
from ..mapping.teacher_mapping import MappingTeacher
from .review_cache import review_settings

PROMPT = """Your only task is to confirm and accurately locate the indicated
space entrances. A portal is an entrance/exit of a distinct room, functional
zone or smaller space (e.g. shower). No physical door or frame is required.
The map shows provisional GPT entrance locations, not guaranteed doors.
For EACH portal examine its supplied photographs and the numbered camera
positions and directions. Confirm only if at least TWO distinct supplied
photographs actually show the SAME entrance/opening or its spatial transition.
A photo of the room alone is not evidence of its entrance. Do not cite two
different doors, irrelevant views, or infer confirmation just from the map.
Use both views to refine the entrance center on the map, not the camera
position. If the evidence is insufficient, return insufficient; additional
photos can be retrieved. If two photos establish there is no meaningful
entrance at the proposed location, return not_entrance.
Do not review objects, materials, opening mechanisms, or geometry edges.
Return exactly {"portals":{"portal ID":{"status":"confirmed/insufficient/not_entrance",
"cell":[x,z],"connects":["region ID"],"description":"short description",
"evidence_refs":["frame:view","frame:view"]}}}.
Each portal must have a decision. Grid indices [x,z] are integers from the
displayed floor map. For confirmed entrances provide the final map location
and connections. Evidence must be drawn from that portal's supplied view
references. For insufficient evidence, cite any useful actual views and
retain the best current location. Do not guess."""


def view_signature(row):
    camera=row[3]
    return tuple(round(float(v),4) for v in
                 list(camera["position"])+list(camera.get("rotation_xyzw") or []))


def distinct_views(rows):
    seen=set()
    result=[]
    for row in rows:
        key=view_signature(row)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def pick_views(data, floor, record, capture, image_paths, all_refs, *, seen=(), preferred=(), limit=6):
    """Reuse the measured-camera proximity/facing selector, not door candidates."""
    from .region_boundary_review import _view_info
    group={"floor":floor.id,"cells":[record["cell"]],"candidates":record["connections"]}
    pool=distinct_views(_view_info(data,group,floor,capture,image_paths,24,all_refs))
    preferred=set(preferred)
    seen=set(seen)
    # Preserve useful previous evidence and then seek new viewpoints.
    ordered=sorted(enumerate(pool),key=lambda p:(p[1][1] not in preferred,p[1][1] in seen,p[0]))
    return [row for _,row in ordered[:limit]]


def validate_confirmation(row, record, picked, shown, floor):
    """Validate only structured output, actual supplied images and distinct poses."""
    from .portal_discovery import validate_discoveries
    if not isinstance(row,dict) or row.get("status") not in {"confirmed","insufficient","not_entrance"}:
        raise ValueError("missing portal photo verdict")
    status=row["status"]
    refs=row.get("evidence_refs",[])
    by_ref={p[1]:p for p in picked}
    if not isinstance(refs,list) or any(not isinstance(r,str) or r not in by_ref for r in refs):
        raise ValueError("evidence must cite this portal's supplied photographs")
    refs=sorted(set(refs))
    if status in {"confirmed","not_entrance"} and len({view_signature(by_ref[r]) for r in refs})<2:
        raise ValueError("two distinct camera views of the same entrance are required")
    if status!="confirmed":
        return {"status":status,"evidence_refs":refs}
    # Reuse the existing coordinate and region-reference validator.
    local_shown={**shown,"views":[v for v in shown["views"] if v["ref"] in by_ref]}
    output={k:row[k] for k in ("cell","connects","description")}
    output["evidence_refs"]=refs
    validated=validate_discoveries({"portals":[output]},local_shown,{}, {floor.id:floor})[0]
    validated.pop("same_as",None)
    validated.update(photo_confirmation="confirmed",discovery_cell=record["cell"],
                     discovery_position=record["position"],
                     photo_evidence_count=len(refs))
    return {"status":"confirmed","evidence_refs":refs,"portal":validated}


def confirm_portals(data, known, floors, capture, config, dest, *, image_paths=None,max_calls=None):
    from .portal_discovery import render_global_map, render_numbered_photos
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    cfg=config.get("portal_review",{})
    batch_size=cfg.get("confirmation_batch_size",4)
    first_views=cfg.get("confirmation_views",6)
    rounds=cfg.get("confirmation_rounds",2)
    if (type(batch_size) is not int or not 1<=batch_size<=4
            or type(first_views) is not int or not 2<=first_views<=8
            or type(rounds) is not int or not 1<=rounds<=3):
        raise ValueError("invalid entrance photo confirmation settings")
    audit={"requests":0,"api_attempts":0,"cache_hits":0,"errors":[],
           "confirmed":0,"pending":0,"not_entrance":0,"selected_photo_count":0}
    verdicts={}
    confirmed={}
    seen=defaultdict(set)
    useful=defaultdict(list)
    all_refs={fid+":"+v for fid,r in data.get("frames",{}).items() for v in r.get("views",{})}
    # Independent bounded budget; no need to repeat the whole floor discovery.
    budget=max_calls if max_calls is not None else len(known)*rounds
    if known and budget>0:
        try:
            teacher=MappingTeacher("gpt",{**review_settings(config["review"],capture,region=True),
                "max_calls_total":budget,"image_detail":"high"},dest)
        except TeacherError as error:
            teacher=None;audit["errors"].append(str(error))
    else:
        teacher=None
    if teacher is not None:
        for round_index in range(rounds):
            groups=defaultdict(list)
            for ident,record in sorted(known.items()):
                if verdicts.get(ident,{}).get("status") in {"confirmed","not_entrance"}:
                    continue
                picked=pick_views(data,floors[record["floor"]],record,capture,image_paths,all_refs,
                    seen=seen[ident],preferred=useful[ident] or record.get("evidence_refs",[]),
                    limit=min(8,first_views+2*round_index))
                if len(picked)<2:
                    verdicts[ident]={"status":"insufficient","reason":"fewer_than_two_available_distinct_views",
                                     "evidence_refs":[]}
                    continue
                if round_index and not ({p[1] for p in picked}-seen[ident]):
                    continue
                groups[record["floor"]].append((ident,picked))
            for fid,group in sorted(groups.items()):
                for start in range(0,len(group),batch_size):
                    if audit["requests"]>=budget:
                        break
                    batch=group[start:start+batch_size]
                    by_ref={}
                    for ident,picked in batch:
                        seen[ident].update(p[1] for p in picked)
                        for row in picked:
                            by_ref.setdefault(row[1],row)
                    picked=list(by_ref.values())
                    audit["requests"]+=1
                    n=audit["requests"]
                    key=f"confirm-{n:03d}"
                    proposals={ident:known[ident] for ident,_ in batch}
                    try:
                        path=dest/(key+"-map.jpg")
                        shown=render_global_map(data,floors[fid],picked,path,proposals)
                        images=[path]+render_numbered_photos(picked,dest,key)
                        targets={ident:{"marker":f"P{i+1}","cell":known[ident]["cell"],
                                      "connects":known[ident]["connections"],
                                      "description":known[ident]["description"],
                                      "view_refs":[p[1] for p in rows]}
                                 for i,(ident,rows) in enumerate(sorted(batch))}
                        context={"scene":data["source"].get("scene"),"phase":"entrance_photo_confirmation",
                                 "map":shown,"entrances":targets}
                        write_json(dest/(key+"-request.json"),context)
                        audit["selected_photo_count"]+=len(picked)
                        result=teacher.json_request(PROMPT,context,images)
                        write_json(dest/(key+"-response.json"),result)
                        if not isinstance(result,dict) or set(result)!={"portals"} or not isinstance(result["portals"],dict) or set(result["portals"])!=set(proposals):
                            raise ValueError("expected exactly one verdict per supplied entrance")
                        invalid=False
                        for ident,rows in batch:
                            try:
                                verdict=validate_confirmation(result["portals"][ident],known[ident],rows,shown,floors[fid])
                                verdicts[ident]=verdict
                                useful[ident]=verdict["evidence_refs"]
                                if verdict["status"]=="confirmed":
                                    confirmed[ident]=verdict["portal"]
                            except (ValueError,TypeError,KeyError) as error:
                                invalid=True
                                audit["errors"].append({"portal":ident,"request":n,"error":str(error)})
                        if invalid:
                            teacher.reject_review(PROMPT,context,images)
                        else:
                            teacher.accept_review(PROMPT,context,images,result)
                    except (TeacherError,OSError,ValueError,TypeError,KeyError,IndexError) as error:
                        audit["errors"].append({"request":n,"error":str(error)})
                        # No failed or malformed request can turn into confirmed evidence.
            if audit["requests"]>=budget:
                break
        audit["api_attempts"]=teacher.calls if isinstance(teacher.calls,int) else 0
        audit["cache_hits"]=teacher.cache_hits if isinstance(teacher.cache_hits,int) else 0
    for ident in known:
        verdicts.setdefault(ident,{"status":"insufficient","reason":"not_confirmed_in_available_budget","evidence_refs":[]})
    pending={ident:{**known[ident],"photo_confirmation":v["status"],"confirmation":v,
                    "reviewed_refs":sorted(seen[ident])}
             for ident,v in verdicts.items() if v["status"]!="confirmed"}
    audit.update(confirmed=len(confirmed),pending=sum(v["status"]=="insufficient" for v in verdicts.values()),
                 not_entrance=sum(v["status"]=="not_entrance" for v in verdicts.values()))
    write_json(dest/"verdicts.json",{"confirmed":confirmed,"unconfirmed":pending})
    write_json(dest/"audit.json",audit)
    return confirmed,pending,audit
