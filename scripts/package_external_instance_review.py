"""Compact no-depth review package; each selected RGB is encoded once.

The original frozen manifest and evidence hashes remain on the server.
Normalized polygons let the reviewer recreate exact outlines and crops.
This package is not a replacement frozen artifact.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import tarfile

from PIL import Image
from cognitive_vln.io import file_digest, read_json, write_json
from cognitive_vln.reasoning.instance_labeler import load_frozen
from cognitive_vln.reasoning.external_instance_review import REVIEW_PROTOCOL, reviewable_refs
from cognitive_vln.reasoning.observation_repair import observation_key
from cognitive_vln.mapping.landmark_tiers import CORE_OBJECTS

OBS_FIELDS=("polygon","center_xyz","bounds_xyz","camera_xyz","confidence",
            "proposal_hint","proposal_alternatives","proposal_source",
            "depth_supported_pixels","mask_pixels","localization_mode",
            "possible_reflection","fusion_surface_refinement")
ROW_FIELDS=("position","views","confidence","kind","detector_evidence",
            "merged_entity_ids","glass_distance_supports","localization_mode")


def export(run,output,quality,workers):
    run=Path(run).resolve()
    output=Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    frozen_path=run/"objects/frozen_instances.json"
    frozen=load_frozen(frozen_path)
    root=frozen_path.parent
    refs=list(dict.fromkeys(frozen["metadata"]["refs"]))
    if not refs:
        raise ValueError("no selected photos")
    with tempfile.TemporaryDirectory(prefix="external-instance-review-") as tmp:
        dest=Path(tmp)/"review"
        (dest/"rgb").mkdir(parents=True)
        (dest/"projected").mkdir()
        def transcode(src,dst):
            if not src.is_file():
                raise FileNotFoundError(src)
            with Image.open(src) as im:
                rgb=im.convert("RGB")
                size=list(rgb.size)
                rgb.save(dst,"WEBP",quality=quality,method=4)
            return size
        def encode(item):
            i,ref=item
            fid,view=ref.split(":",1)
            source=root/"detector_rgb"/fid/(view+".jpg")
            path=f"rgb/{i:04d}.webp"
            size=transcode(source,dest/path)
            return ref,{"path":path,"source_pixels":size,"source_sha256":file_digest(source)}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            images=dict(pool.map(encode,enumerate(refs)))
        print(f"Encoded {len(images)} unique selected images",flush=True)
        rows={}
        for eid,row in sorted(frozen["instances"].items()):
            ev=frozen["evidence"][eid]
            observations=[]
            for i,obs in enumerate(row.get("attributes",[])):
                v=obs["values"]
                if obs["frame"] not in images:
                    raise ValueError(f"unavailable acquired RGB for {eid}: {obs['frame']}")
                observations.append({"index":i,"ref":obs["frame"],
                    "observation_key":observation_key(obs),
                    **{k:v[k] for k in OBS_FIELDS if k in v}})
            def pointer(v):
                return {k:v[k] for k in ("observation_index","observation_key",
                    "surface_risk","native_pixels","native_crop_pixels") if k in v}
            contexts=[]
            for n,c in enumerate(ev.get("projected_contexts",[])):
                path=f"projected/{eid}-{n}.webp"
                transcode(root/c["path"],dest/path)
                contexts.append({**{k:v for k,v in c.items() if k not in ("path","sha256")},"path":path})
            rows[eid]={**{k:row[k] for k in ROW_FIELDS if k in row},
                       "observations":observations,"primary_views":ev["views"],
                       "reviewable_refs":reviewable_refs(frozen,eid),
                       "primary_evidence":{k:pointer(v) for k,v in ev.get("view_images",{}).items()},
                       "survey_evidence":{k:pointer(v) for k,v in ev.get("survey_views",{}).items()},
                       "projected_contexts":contexts}
        baseline=read_json(run/"replay-baseline.json")
        cameras={}
        for ref in refs:
            fid,view=ref.split(":",1)
            record=baseline["frames"][fid]["views"][view]
            cameras[ref]={"camera":record["camera"],"source":record.get("source","simulator")}
        write_json(dest/"review_manifest.json",{"protocol":REVIEW_PROTOCOL,
            "input_sha256":file_digest(frozen_path),"identity":frozen["identity"],
            "instance_count":len(rows),"image_count":len(images),"images":images,
            "cameras":cameras,"core_categories":list(CORE_OBJECTS),
            "prompt_classes":frozen["metadata"].get("prompt_classes",[]),"instances":rows})
        for name in ("summary.json","global-photo-audit.json","acquisition-audit.json",
                     "original-photo-audit.json"):
            if (run/name).is_file():
                shutil.copy2(run/name,dest/name)
        for name in ("spatial-merge-audit.json","sam31_range_audit.json","sam31_proposal_audit.json",
                     "sam31-prefetch.json","instance-evidence-pipeline.json","instance_view_selection_audit.json"):
            if (root/name).is_file():
                shutil.copy2(root/name,dest/name)
        output.parent.mkdir(parents=True,exist_ok=True)
        with tarfile.open(output,"w:gz",compresslevel=3) as tar:
            tar.add(dest,arcname="review")
    print(f"Exported {len(rows)} instances, {len(images)} shared RGB images; {output.stat().st_size/1024**2:.2f} MiB: {output}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--quality",type=int,default=86)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if not 1<=args.quality<=100 or not 1<=args.workers<=16:
        p.error("invalid quality or worker count")
    export(args.run,args.output,args.quality,args.workers)


if __name__=="__main__":
    main()
