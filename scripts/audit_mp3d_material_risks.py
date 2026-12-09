"""Offline risk-family inventory for the official Matterport3D .house labels.

Never read this audit from the mapper. Generic labels do not reveal material.
Count object records, not camera observations or categories.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import re

# Deliberately separate confirmed label descriptions from potential risk.
RULES={
    "structural_glazing":r"\b(window|glass door|glass doors|glass wall|glass panel|glass partition|shower glass|bathroom glass|shower door|shower wall|shower stall|shower cabin)\b",
    "reflective":r"\b(mirror|chrome|stainless steel|polished metal|reflective)\b",
    "horizontal_furniture":r"\b(table|desk|counter|countertop|shelf|shelves)\b",
    "cabinet_or_display":r"\b(cabinet|wardrobe|dresser|display case|showcase|hutch|aquarium|fish tank)\b",
    "compact_container":r"\b(bottle|cup|glass|goblet|vase|jar|pitcher|bowl|plate|trophy|candle holder)\b",
    "thin_or_lighting":r"\b(railing|banister|chandelier|lamp|light fixture|faucet|tap|shower head|showerhead|curtain|blind|blinds|screen|bird cage|hanger|bicycle|ladder)\b",
    "water":r"\b(swimming pool|pool|water surface|pond|fountain|aquarium|fish tank)\b",
    "specular_appliance":r"\b(sink|refrigerator|dishwasher|microwave|oven|kettle|washing machine|television|monitor)\b",
}

def normalize(name):
    return " ".join(name.lower().replace("_"," ").replace("-"," ").split())

def groups(name):
    s=normalize(name)
    matched=[k for k,p in RULES.items() if re.search(p,s)]
    if s=="pool table" or "pool cue" in s or "pool stick" in s:
        matched=[k for k in matched if k!="water"]
    if any(k in matched for k in ("structural_glazing","reflective","horizontal_furniture","cabinet_or_display","thin_or_lighting")) and "glass" in s:
        matched=[k for k in matched if k!="compact_container"]
    return matched

def scene_ids(paths):
    ids=set()
    for p in paths:
        opener=gzip.open if p.suffix==".gz" else open
        with opener(p,"rt",encoding="utf-8") as f:
            for e in json.load(f)["episodes"]:
                ids.add(Path(e["scene_id"]).stem)
    return ids

def scan(root, selected=None):
    scenes=sorted(root.rglob("*.house"))
    if selected is not None:
        scenes=[p for p in scenes if p.stem in selected]
    if not scenes:
        raise FileNotFoundError(f"No requested .house files in {root}")
    if len({p.stem for p in scenes})!=len(scenes):
        raise ValueError("Duplicate scene .house file")
    counts=Counter(); families=Counter(); coverage=defaultdict(set)
    per_scene={}; explicit=Counter(); objects=[]
    for p in scenes:
        rows=[l.split() for l in p.read_text(encoding="utf-8").splitlines()]
        cats={int(r[1]):r[3] for r in rows if r and r[0]=="C" and len(r)>=4}
        local=Counter()
        for r in rows:
            if not r or r[0]!="O" or len(r)<4: continue
            label=cats.get(int(r[3]),"<missing_category>")
            counts[label]+=1
            matched=groups(label)
            if not matched: continue
            # Glass and mirror labels are not always material facts: use
            # the raw label description and keep each physical annotation.
            if re.search(r"\b(glass|mirror|transparent|crystal|chrome|stainless steel)\b",normalize(label)):
                explicit[label]+=1
            for g in matched:
                families[g]+=1;coverage[g].add(p.stem);local[g]+=1
            objects.append({"scene":p.stem,"object_id":int(r[1]),"raw_label":label,"risk_families":matched})
        per_scene[p.stem]=dict(local)
    return {"scene_count":len(scenes),"missing_requested_scenes":sorted((selected or set())-{p.stem for p in scenes}),
            "total_object_records":sum(counts.values()),"unique_risk_candidates":len(objects),
            "families":{k:{"candidate_objects":v,"scenes":len(coverage[k])} for k,v in families.items()},
            "explicit_material_or_mirror_label_counts":dict(explicit.most_common()),
            "raw_label_counts":dict(counts.most_common()),"per_scene":per_scene,
            "objects":objects,"note":"Generic categories are material candidates, not confirmed glass. Families overlap. Official labels are evaluation-only."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene-root",type=Path,default=Path("data/scene_datasets/mp3d"))
    p.add_argument("--annotation",type=Path,action="append",default=[],
                   help="Optional R2R-CE JSON/JSON.GZ split (repeat for all splits)")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    report=scan(a.scene_root,scene_ids(a.annotation) if a.annotation else None)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in {"objects","raw_label_counts","per_scene"}},indent=2))
    if report["missing_requested_scenes"]:
        raise SystemExit("Some requested R2R scenes are missing; inventory is incomplete")

if __name__=="__main__":
    main()
