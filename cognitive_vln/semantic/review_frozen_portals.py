"""Supplement structural doors on a frozen map using its archived evidence."""
import argparse
from collections import Counter
from pathlib import Path

from ..io import read_json, write_json
from ..mapping.semantic import route_points
from .annotation import audit_region_connectivity
from .map import project_on_path
from .portal_review import bind_structural_portals, route_portal_events, run_portal_review


def apply_portal_overlay(data):
    """Leave all instance bindings and graph topology in place."""
    bind_structural_portals(data)
    geometry = data["geometry"]
    portals = data["semantic"]["portals"]
    witnesses = {eid for p in portals.values() for eid in p["geometry_edges"]}
    def update(edge, route, path):
        previous = edge.get("events", [])
        events = [event for event in previous if not (
            event["type"] == "cross_portal" and "portal" in event)]
        if witnesses.intersection(route):
            def project(point, **kwargs):
                return project_on_path(path, point, **kwargs)
            events.extend(route_portal_events(data, route, project))
        if events != previous:
            edge["events"] = sorted(events, key=lambda event:event["s_m"])
    for eid, edge in geometry["edges"].items():
        update(edge, [eid], edge["path"])
    for edge in data["decision_graph"]["edges"].values():
        route = edge["geometry_edges"]
        path = route_points(geometry["edges"], route) if witnesses.intersection(route) else []
        update(edge, route, path)
    return {"confirmed_portals":len(portals),
            "bound_portals":sum(bool(p.get("geometry_edges")) for p in portals.values()),
            "within_region":sum(p.get("scope")=="within_region" for p in portals.values()),
            "visual_only":len(data["semantic"].get("unbound_portals",{})),
            "kinds":dict(Counter(p["kind"] for p in portals.values())),
            "motions":dict(Counter(p["motion"] for p in portals.values() if p["kind"]=="door")),
            "materials":dict(Counter(p["material"] for p in portals.values() if p["kind"]=="door"))}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map",required=True,type=Path)
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--detector-rgb",type=Path,help="Optional archived full-resolution image directory")
    parser.add_argument("--views-per-floor",type=int,help="Optional explicit cap per map layer (default: no cap; 0 = map-only ablation)")
    args=parser.parse_args(argv)
    dest=args.output.resolve()
    if (dest/"map.json").exists() or args.map.resolve()==dest/"map.json":
        parser.error("Use a new output map path")
    from ..run_identity import require_current_revision
    data=read_json(args.map)
    require_current_revision(data["source"])
    cfg=read_json(args.config)
    if args.views_per_floor is not None:
        if args.views_per_floor<0:parser.error("--views-per-floor must be nonnegative")
        cfg.setdefault("portal_review",{})["max_views_per_floor"]=args.views_per_floor
    capture=Path(data["capture_root"])
    image_paths=None
    if args.detector_rgb:
        refs=data.get("semantic_observation_audit",{}).get("detector_refs",[])
        image_paths={ref:args.detector_rgb/fid/(view+".jpg")
                     for ref in refs for fid,view in [ref.split(":",1)]}
    audit=run_portal_review(data,capture,cfg,dest/"portal-review",image_paths=image_paths)
    if audit["unreviewed"]:
        raise RuntimeError(f"Portal review has unresolved requests; see {dest/'portal-review'/'audit.json'}")
    bindings=apply_portal_overlay(data)
    audit_region_connectivity(data)
    summary={"input_map":str(args.map.resolve()), "candidate_scopes":audit.get("candidate_scopes",{}),
             "candidate_count":audit["candidate_count"],"unreviewed_count":len(audit["unreviewed"]),
             "reviewed_candidates":len(data["semantic"].get("portal_reviews",{})),
             "uncertain":sum(r["kind"]=="uncertain" for r in data["semantic"].get("portal_reviews",{}).values()),
             "entities":len(data["semantic"]["entities"]),"nodes":len(data["geometry"]["nodes"]),
             "edges":len(data["geometry"]["edges"]),"regions":len(data["semantic"]["regions"]),
             "calls":audit["api_attempts"],"requests":audit["requests"],"review_status":audit["status"],
             "planned_photo_count":audit.get("planned_photo_count",0),
             "reviewed_view_count":audit.get("reviewed_view_count",0),
             "regions_without_images":audit.get("regions_without_images",[]),
             "discovered_portals":audit.get("discovered_portals",0),
             "discovery_requests":audit.get("discovery_requests",0),
             "photo_confirmation":audit.get("photo_confirmation",{}),
             "invalid_portal_rows":len(audit.get("invalid_rows",[])),**bindings}
    data["source"]["frozen_structural_portal_review"]=summary
    write_json(dest/"map.json",data)
    write_json(dest/"summary.json",summary)
    print(summary,flush=True)


if __name__ == "__main__":
    main()
