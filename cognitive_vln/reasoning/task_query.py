"""Atomic map retrieval facts, not an instruction parser or action policy."""
from .semantic_atoms import atom
from ..mapping.semantic import ALIASES
from ..mapping.object_vocabulary import known_object_category, object_category_relation

# Normalize atomic terms only; never extract clauses or stages from instruction text.
def canonical(text):
    text = " ".join(text.casefold().split())
    synonyms = {"stools":"stool", "tables":"table", "sofas":"sofa", "couches":"couch", "chairs":"chair", "washbasin":"sink",
                "beds":"bed", "sinks":"sink", "tv room":"theater room", "home cinema":"theater room",
                "home theater":"theater room", "theatre room":"theater room", "theater":"theater room", "theatre":"theater room", "cinema":"theater room",
                "arching":"curved", "arched":"curved"}
    text = synonyms.get(text, text)
    for name, values in ALIASES.items():
        # Keep distinct physical categories distinct.
        if name in {"sofa","bed","door","mirror","bathroom","television","theater"} and text in values:
            return name
    return text


def canonical_object(text):
    """Use exact canonical type equality for object queries, not for room/attribute names."""
    return known_object_category(text, strip_modifiers=False) or canonical(text)


RELATIONS = {"near", "inside", "outside", "threshold", "front", "behind", "left_side",
             "right_side", "foot_of_bed", "head_of_bed", "middle", "between"}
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
    return {"kind":value["kind"], "category":canonical_object(category) if value["kind"]=="object" else canonical(category), "attributes":
            {canonical(k):canonical(v) for k,v in attributes.items()},
            "region":canonical(region) if region else "", "relation":relation,
            "references":[canonical_object(x) for x in refs]}


def region_matches(category, region):
    labels=[region.get("category",""), region.get("label",""),*region.get("features",[])]
    if canonical(category) in {canonical(s) for s in labels if s}:
        return True
    # Uncertain room features are retrieval evidence, not identity proof.
    if canonical(category)=="theater room":
        return {"sofa","television"} <= {canonical(s) for s in region.get("features",[])}
    return False


def category_matches(target, entity):
    return canonical_object(target["category"]) in {canonical_object(x) for x in
        [entity.get("category",""),entity.get("name",""),*entity.get("aliases",[])] if x}


def category_family_matches(target, entity):
    # Use observed category only; an embedding alias cannot establish a subtype.
    return object_category_relation(target["category"], entity.get("category", "")) == "family_hint"


def matches_target(target, entity, regions=None, *, relaxed=False):
    if target["kind"]!="object" or entity.get("status")=="rejected":
        return False
    exact = category_matches(target, entity)
    if relaxed:
        return exact or category_family_matches(target, entity)
    if not exact:
        return False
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
                     "match":("semantic_label_hint" if e.get("label_match")=="embedding_hint" else
                              "attribute_and_region_match" if matches_target(target,e,planner.regions) else
                              "category_only" if category_matches(target,e) else "category_family_hint"),
                     "semantic_similarity":e.get("semantic_similarity"),
                     "approaches":target_approaches(target,e),"relation_verified":bool(target_approaches(target,e,strict_relation=True)) if target["relation"]!="inside" else any(t["kind"]=="inside" for t in e.get("targets",[])),"status":e.get("status","mapped")}
                if "detector_evidence" in e:
                    row["detector_tier"]=e["detector_evidence"]["tier"]
                    row["detector_confidence"]=e["confidence"]
                # Spatial relationships are evidence, not invented labels or hard filters.
                related=[]
                if e.get("position") and target["references"]:
                    from math import dist
                    for oid,other in planner.entities.items():
                        if oid==eid or not other.get("position") or other.get("status")=="rejected":
                            continue
                        if canonical_object(other["category"]) in target["references"]:
                            gap=dist(e["position"][::2],other["position"][::2])
                            related.append({"entity":oid,"category":other["category"],"position":other["position"],"xz_distance_m":round(gap,2)})
                row["reference_objects"]=sorted(related,key=lambda x:x["xz_distance_m"])[:3]
                rows.append(row)
            rows.sort(key=lambda r:({"attribute_and_region_match":0, "category_only":1, "category_family_hint":2}.get(r["match"],3),
                r["status"]=="uncertain" or (r.get("detector_tier")=="candidate" and r["status"] not in {"confirmed","corrected","gpt_observed"}),r["entity"]))
        result.append({"query":target,"matches":rows[:6]})
    return result

