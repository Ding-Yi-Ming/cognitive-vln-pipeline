#!/usr/bin/env python3
"""Prepare Boxer RGB-only input from the original SAM fusion light archive.

Never read the archive's fused instances, point clouds or reviewed labels.
The original pose and intrinsics must match the frozen map.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.io import read_json, write_json
from cognitive_vln.v3.boxer_boxes import get_view, proposal


def prepare(archive, data, output, refs=None, max_views=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"choose a new directory: {output}")
    with ZipFile(archive) as z:
        views = json.loads(z.read("observations/views.json"))
        refs = list(refs) if refs is not None else sorted(views)
        if len(set(refs)) != len(refs):
            raise ValueError("duplicate view requests")
        if max_views is not None:
            refs = refs[:max_views]
        if not refs:
            raise ValueError("no views requested")
        selected = set(refs)
        rows = {}
        with z.open("segmentation/masks.jsonl") as f:
            for line in f:
                row = json.loads(line)
                if row["ref"] in selected:
                    if row["ref"] in rows:
                        raise ValueError("duplicate mask view")
                    rows[row["ref"]] = row["masks"]
        manifest = []
        for ref in refs:
            camera = get_view(data, ref)["camera"]
            v = views[ref]
            if v["camera"] != camera:
                raise ValueError(f"archive calibration differs at {ref}")
            member = v["rgb_preview"]
            if not member.startswith("observations/rgb/"):
                raise ValueError("not an original unmarked RGB preview")
            props = [proposal(mask) for mask in rows[ref]]
            if not props:
                continue
            name = f"view-{len(manifest):05d}{Path(member).suffix}"
            manifest.append({"ref":ref,"image":name,"proposals":props,
                             "archive_path":member,"image_kind":"unmarked_rgb_preview"})
        output.mkdir(parents=True)
        for row in manifest:
            (output/row["image"]).write_bytes(z.read(row["archive_path"]))
    write_json(output/"manifest.json",manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True)
    parser.add_argument("--map",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--refs",help="JSON list of explicit mapping frame refs")
    parser.add_argument("--max-views",type=int)
    args=parser.parse_args()
    if args.max_views is not None and args.max_views<1:
        parser.error("--max-views must be positive")
    rows=prepare(args.archive,read_json(args.map),args.output,
                 read_json(args.refs) if args.refs else None,args.max_views)
    print(f"Prepared {len(rows)} unmarked mapping images and "
          f"{sum(len(r['proposals']) for r in rows)} raw SAM queries.")


if __name__=="__main__":
    main()
