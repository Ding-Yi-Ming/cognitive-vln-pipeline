"""Model-owned task progress and structured map queries, never an action policy."""
import json
from .semantic_atoms import atom
from ..v2.semantic import ALIASES

# Normalize atomic terms only; never extract clauses or stages from instruction text.
def canonical(text):
    text = " ".join(text.casefold().split())
    synonyms = {"stools":"stool", "bar stool":"stool", "bar stools":"stool", "tables":"table", "sofas":"sofa", "couches":"couch", "chairs":"chair", "washbasin":"sink",
                "beds":"bed", "sinks":"sink", "tv room":"theater room", "home cinema":"theater room",
                "home theater":"theater room", "theatre room":"theater room", "theater":"theater room", "theatre":"theater room", "cinema":"theater room",
                "arching":"curved", "arched":"curved"}
    text = synonyms.get(text, text)
    for name, values in ALIASES.items():
        # Keep distinct physical categories distinct.
        if name in {"sofa","bed","door","mirror","bathroom","television","theater"} and text in values:
            return name
    return text


RELATIONS = {"near", "inside", "outside", "threshold", "front", "behind", "left_side",
             "right_side", "foot_of_bed", "head_of_bed", "middle", "between"}
QUERY_EXAMPLE = {"kind":"object", "category":"sofa", "attributes":{"shape":"curved"},
                 "region":"living room", "relation":"near", "references":[]}
SYSTEM = """You maintain brief navigation progress and request structured map evidence.
Use the original instruction, previous progress, actual executed motion/history and current observation.
Do not select an action, STOP, invent completed steps, or use planned routes as executed evidence.
At start completed must be empty. Advance or correct progress using actual evidence only.
Return one compact JSON object with completed (short phrase, max 12 words), current (short next
instruction phase, max 12 words), current_targets (up to 3 queries for that phase), goal_targets
(up to 3 queries for the final destination; retain previous goal when known). No prose.
Each query: kind object or region, category one short noun phrase, attributes optional object of
short factual discriminators (shape, color, material, size, content), region optional room category,
relation one of near, inside, outside, threshold, front, behind, left_side, right_side, foot_of_bed,
head_of_bed, middle, between, references optional list of up to 2 short object categories.
Do not embed attributes/relations in category. Examples: arching couch -> category sofa,
attributes shape curved; stop at foot of bed -> category bed, relation foot_of_bed;
tables by couch -> category table, references [sofa]; middle island chair -> category stool or chair,
relation middle, references [kitchen island]; doorway to toilet -> category toilet, region bathroom,
relation threshold. A theater is a theater room, not a long description.
If no landmark is relevant, return an empty list. Never assume a query is an observed object."""


def short(text, limit=12):
    if not isinstance(text, str) or len(text)>120 or len(text.split())>limit:
        raise ValueError("task progress must be a short phrase")
    return text.strip()


def query(value):
    if not isinstance(value, dict) or value.get("kind") not in {"object", "region"}:
        raise ValueError("invalid query kind")
    category = value.get("category")
    if not atom(category):
        raise ValueError("query category must be atomic")
    attributes = value.get("attributes", {})
    if not isinstance(attributes, dict) or len(attributes)>3 or not all(
            atom(k,3) and atom(v) for k,v in attributes.items()):
        raise ValueError("invalid query attributes")
    region = value.get("region") or ""
    if region and not atom(region,4):
        raise ValueError("invalid query region")
    relation = value.get("relation") or ("inside" if value["kind"]=="region" else "near")
    if relation not in RELATIONS:
        raise ValueError("invalid query relation")
    refs = value.get("references", [])
    if not isinstance(refs,list) or len(refs)>2 or any(not atom(x) for x in refs):
        raise ValueError("invalid query references")
    return {"kind":value["kind"], "category":canonical(category), "attributes":
            {canonical(k):canonical(v) for k,v in attributes.items()},
            "region":canonical(region) if region else "", "relation":relation,
            "references":[canonical(x) for x in refs]}


def validate_state(value, first=False):
    if not isinstance(value, dict):
        raise ValueError("task state must be JSON object")
    result={"completed":short(value["completed"]), "current":short(value["current"])}
    if not result["current"]:
        raise ValueError("current phase required")
    if first:
        result["completed"]=""
    for key in ("current_targets","goal_targets"):
        rows=value[key]
        if not isinstance(rows,list) or len(rows)>3:
            raise ValueError("too many retrieval queries")
        result[key]=[query(row) for row in rows]
    return result


def update_state(worker, instruction, previous, history, observation, image):
    """One bounded JSON generation; malformed output never fabricates progress."""
    first=not history
    context={"instruction":instruction,"previous":previous,
             "executed_history":history[-4:], "current_observation":observation,
             "query_example":QUERY_EXAMPLE, "first":first}
    request={"operation":"task_state","system":SYSTEM,
             "prompt":json.dumps(context,ensure_ascii=False,separators=(",",":")),
             "max_new_tokens":384,"image":image}
    response=worker.call(request)
    try:
        raw=response["text"].strip()
        lines=raw.splitlines()
        if len(lines)>=3 and lines[0].lower() in {"```json","```"} and lines[-1]=="```":
            raw="\n".join(lines[1:-1])
        state=validate_state(json.loads(raw), first=first)
        return {**state,"status":"ok"},{"status":"ok","input":request,**response}
    except (KeyError,TypeError,ValueError,AttributeError) as error:
        # Rank still receives the original instruction and actual history. An invalid
        # state is explicitly unknown, not silently interpreted as completion.
        state=dict(previous or {"completed":"","current":"unresolved","current_targets":[],"goal_targets":[]})
        return {**state,"status":"invalid"},{"status":"invalid","error":str(error),"input":request,**response}


def region_matches(category, region):
    labels=[region.get("category",""), region.get("label",""),*region.get("features",[])]
    if canonical(category) in {canonical(s) for s in labels if s}:
        return True
    # Uncertain room features are retrieval evidence, not identity proof.
    if canonical(category)=="theater room":
        return {"sofa","television"} <= {canonical(s) for s in region.get("features",[])}
    return False


def category_matches(target, entity):
    return canonical(target["category"]) in {canonical(x) for x in
        [entity.get("category",""),entity.get("name",""),*entity.get("aliases",[])] if x}


def matches_target(target, entity, regions=None, *, relaxed=False):
    if target["kind"]!="object" or entity.get("status")=="rejected" or not category_matches(target,entity):
        return False
    if relaxed:
        return True
    if target["region"] and regions is not None:
        if not region_matches(target["region"],regions.get(entity.get("region"),{})):
            return False
    attrs={canonical(k):canonical(v) for k,v in entity.get("attributes",{}).items()}
    return all(attrs.get(k)==v for k,v in target["attributes"].items())


def target_approaches(target, entity, *, strict_relation=False):
    rows=entity.get("targets",[])
    relation=target["relation"]
    exact=[r for r in rows if r["kind"]==relation or (relation=="near" and r["kind"] in {"near_landmark","near_live_landmark"})]
    if exact:
        return exact
    return [] if strict_relation and relation not in {"near","inside"} else rows


def retrieve(planner, queries):
    """Include distinct matching instances, and distinguish exact from uncertain evidence."""
    result=[]
    for target in queries:
        if target["kind"]=="region":
            rows=[{"region_id":k,"category":r["category"],"features":r.get("features",[]),
                   "anchors":r["anchors"],"status":r.get("status","mapped")}
                  for k,r in planner.regions.items() if region_matches(target["category"],r)]
        else:
            rows=[]
            for eid,e in planner.entities.items():
                if not matches_target(target,e,planner.regions,relaxed=True):
                    continue
                region=planner.regions.get(e.get("region"),{})
                row={"entity":eid,"category":e["category"],"attributes":e.get("attributes",{}),
                     "region":region.get("label"),"position":e.get("position"),
                     "match":"attribute_and_region_match" if matches_target(target,e,planner.regions) else "category_only",
                     "approaches":target_approaches(target,e),"relation_verified":bool(target_approaches(target,e,strict_relation=True)) if target["relation"]!="inside" else any(t["kind"]=="inside" for t in e.get("targets",[])),"status":e.get("status","mapped")}
                # Spatial relationships are evidence, not invented labels or hard filters.
                related=[]
                if e.get("position") and target["references"]:
                    from math import dist
                    for oid,other in planner.entities.items():
                        if oid==eid or not other.get("position") or other.get("status")=="rejected":
                            continue
                        if canonical(other["category"]) in target["references"]:
                            gap=dist(e["position"][::2],other["position"][::2])
                            related.append({"entity":oid,"category":other["category"],"position":other["position"],"xz_distance_m":round(gap,2)})
                row["reference_objects"]=sorted(related,key=lambda x:x["xz_distance_m"])[:3]
                rows.append(row)
            rows.sort(key=lambda r:(r["match"]!="attribute_and_region_match",r["entity"]))
        result.append({"query":target,"matches":rows[:6]})
    return result
