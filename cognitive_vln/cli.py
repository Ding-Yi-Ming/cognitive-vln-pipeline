"""The single public entry point for the current mapping and evaluation protocol."""
import argparse
from pathlib import Path
import sys

from .io import read_json
from .v2 import build, manual, reference_audit
from .v2.range_observations import EVIDENCE_PROTOCOL
from .v2.stair_graph import ELEVATION_CONNECTOR_PROTOCOL
from .v3 import evaluate, map as review, region_refine

CONFIG = "configs/main.json"


def map_scene(argv):
    parser = argparse.ArgumentParser(description="Run random-task GPT mapping, freeze geometry, and require full GPT review.")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an existing run within its original random task budget")
    parser.add_argument("--teacher-max-calls", type=int)
    parser.add_argument("--no-detector", action="store_true", help="Use GPT and RGB-D without YOLOE")
    args = parser.parse_args(argv)
    root = Path(args.output).resolve()
    capture, geometry, final = (root/n for n in ("capture", "geometry", "map"))
    if (final/"map.json").exists():
        raise FileExistsError("final map already exists; choose a new output directory")
    if not args.resume and (capture/"capture.json").exists():
        raise FileExistsError("capture exists; use --resume or a new output directory")
    cfg = read_json(args.config)
    if args.resume and (capture/"capture.json").exists():
        if read_json(capture/"config.json")!=cfg:
            raise ValueError("resume requires identical mapping settings")
        if read_json(capture/"capture.json")["tasks"]<cfg["mapping_tasks"]:
            manual.main(["--config",args.config,"--output",str(capture),"--resume"]+
                        (["--teacher-max-calls",str(args.teacher_max_calls)] if args.teacher_max_calls is not None else [])+
                        (["--no-detector"] if args.no_detector else []))
    else:
        manual.main(["--config",args.config,"--output",str(capture)]+
                    (["--teacher-max-calls",str(args.teacher_max_calls)] if args.teacher_max_calls is not None else [])+
                        (["--no-detector"] if args.no_detector else []))
    def compatible(path):
        source=read_json(path).get("source",{})
        return (source.get("instance_fusion_protocol")==build.INSTANCE_FUSION_PROTOCOL
                and source.get("mapping_evidence_protocol")==EVIDENCE_PROTOCOL
                and source.get("elevation_connector_protocol")==ELEVATION_CONNECTOR_PROTOCOL)
    if (geometry/"map.json").exists() and not compatible(geometry/"map.json"):
        # Preserve old intermediate outputs, but never reuse incompatible instance associations.
        geometry=root/"geometry_current"
        if (geometry/"map.json").exists() and not compatible(geometry/"map.json"):
            raise ValueError("incompatible intermediate map; use a fresh output directory")
    if not (geometry/"map.json").exists():
        build.main(["--config",args.config,"--capture",str(capture),"--output",str(geometry)]+
                   (["--no-detector"] if args.no_detector else []))
    review.main(["--map",str(geometry/"map.json"),"--config",args.config,"--output",str(final)])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="cognitive-vln", description=__doc__)
    parser.add_argument("command", choices=["map", "evaluate", "reference-audit", "refine-regions"],
                        help="map: complete GPT mapping; evaluate: frozen-map navigation; reference-audit: independent post-freeze GT audit; refine-regions: region-only map ablation")
    if not argv or argv[0] in ("-h","--help"):
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    return {"map":map_scene,"evaluate":evaluate.main,"reference-audit":reference_audit.main,"refine-regions":region_refine.main}[command](argv[1:])


if __name__ == "__main__":
    main()
