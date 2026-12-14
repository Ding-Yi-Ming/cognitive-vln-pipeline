"""Evaluate the current frozen map with independent held-out tasks."""
import argparse
from collections import Counter
import csv
from contextlib import ExitStack
from importlib.util import find_spec
from math import dist
from pathlib import Path
from statistics import mean

from ..habitat import Habitat
from ..io import file_digest, read_json, write_json
from ..metrics import navigation_metrics
from ..pipeline.cli import annotation, immutable, locked, runtime, scene, task_from, write_jsonl
from ..mapping.geometry import Floor
from ..mapping.stair_graph import ELEVATION_CONNECTOR_PROTOCOL
from ..mapping.coverage import assert_connected_graph
from ..worker import ModelWorker
from ..sam31_detector import open_detector
from ..mapping.object_vocabulary import prompt_vocabulary
from .navigation import navigate
from .annotation import GLOBAL_REGION_PROTOCOL, audit_region_connectivity
from ..mapping.semantic import LANDMARK_HIERARCHY_PROTOCOL, LOCAL_OBJECT_ACTIVATION_M
from .embedding_search import EmbeddingSearch
from .ordered_retrieval import ORDERED_RETRIEVAL_PROTOCOL
from .candidate_ranker import EttinRanker
from .candidate_supplement import load_supplement, DEFAULT_GAP, SUPPLEMENT_MODELS, WorkerBlinkSupplement
from .entity_proximity import PROTOCOL as ENTITY_BINDING_PROTOCOL


RADII=(3.,.75)


def all_scene_episodes(cfg, mapping):
    episodes = [
        {"id": str(row["episode_id"]), "trajectory_id": row["trajectory_id"],
         "start": row["start_position"], "rotation": row["start_rotation"],
         "instruction": row["instruction"]["instruction_text"]}
        for row in annotation(cfg["annotation"])["episodes"]
        if row["scene_id"].removeprefix("data/scene_datasets/") == cfg["scene"]
    ]
    ids = {row["id"] for row in episodes}
    if not episodes or len(ids) != len(episodes):
        raise ValueError("expected nonempty, unique official episodes for the frozen scene")
    mapping_ids = {str(row["id"]) for row in mapping}
    return {
        "dataset": "R2R-CE-v1-3", "split": cfg["dataset_split"], "scene": cfg["scene"],
        "annotation_sha256": file_digest(cfg["annotation"]),
        "selection": "all official episodes for the frozen scene in this split",
        "mapping": mapping, "evaluation": episodes,
        "mapping_episode_ids_in_evaluation": sorted(ids & mapping_ids),
    }

def rank_diagnostics(decisions,reference):
    index=0
    seen=offered=picked=0
    for log in decisions:
        pos=log["position"]
        index=min(range(index,len(reference)),key=lambda i:dist(pos,reference[i]))
        if index==len(reference)-1:
            continue
        target=next((p for p in reference[index+1:] if dist(p,reference[index])>=.50),reference[-1])
        separation=dist(pos,target)
        if not .24<=separation<=2.:
            continue
        seen+=1
        progressing=[c["id"] for c in log["candidates"] if len(c["path"])>1 and
                     separation-min(dist(p,target) for p in c["path"][1:])>=min(.24,separation/2)]
        offered+=bool(progressing)
        picked+=log["selected_id"] in progressing
    return {"eligible_decisions":seen,"correct_direction_offered":offered,"correct_direction_selected":picked}



def goal_candidate_coverage(sim, decisions, goal, radius=3.):
    """Post-navigation oracle diagnostic only; never enters planner inputs.

    Count checked movement endpoints within the official geodesic success
    radius when the robot is still outside it. This measures direct endpoint
    coverage, not every potentially correct intermediate waypoint.
    """
    cache={}
    def distance(point):
        key=tuple(point)
        if key not in cache:
            cache[key]=sim.path(point,goal)[0]
        return cache[key]
    result={"outside_goal_decisions":0,"goal_endpoint_offered":0,"goal_endpoint_selected":0}
    for decision in decisions:
        if distance(decision["position"]) < radius:
            continue
        result["outside_goal_decisions"]+=1
        close={o["id"] for o in decision["candidates"]
               if o["kind"] in {"known","local"} and len(o.get("path",[]))>1
               and distance(o["path"][-1]) < radius}
        result["goal_endpoint_offered"]+=bool(close)
        result["goal_endpoint_selected"]+=decision.get("selected_id") in close
    return result


def evaluate_trajectory(sim, run, goal, reference):
    steps=run["steps"]
    points={tuple(row["position"]) for row in steps}
    distances={p:sim.path(p,goal)[0] for p in points}
    final=distances[tuple(steps[-1]["position"])]
    start=distances[tuple(steps[0]["position"])]
    minimum=min(distances.values())
    scores={}
    for radius in RADII:
        metrics=navigation_metrics(steps,run["stopped"],start,final,reference,radius)
        metrics.update(osr=int(minimum<radius),wrong_stop=int(run["stopped"] and not metrics["sr"]))
        scores[f"{radius:g}"]=metrics
    return scores


def arrivals(row,tolerance):
    attempts=known=ok=ok_known=0
    for i,decision in enumerate(row["decisions"]):
        option=next((r for r in decision["candidates"] if r["id"]==decision.get("selected_id")),None)
        if not option or len(option["path"])<=1:
            continue
        attempts+=1
        mapped=option["kind"]=="known"
        known+=mapped
        if "action_index_end" in decision:
            position=row["steps"][decision["action_index_end"]]["position"]
        elif i+1<len(row["decisions"]):
            position=row["decisions"][i+1]["position"]
        else:
            position=row["steps"][-1]["position"]
        arrived=(dist(position,option["path"][-1])<=tolerance and
                 dist(position,decision["position"])>.06)
        ok+=arrived
        ok_known+=arrived and mapped
    return {"attempted_movement":attempts,"attempted_known":known,"arrived_movement":ok,"arrived_known":ok_known}


def per_episode(sim,raw,episode,goals,references,cfg):
    eid=episode["id"]
    ref=references[eid]["locations"]
    criterion=evaluate_trajectory(sim,raw,goals[eid]["goals"][0]["position"],ref)
    return {**raw,"episode_id":eid,"instruction":episode["instruction"],"trajectory_id":episode["trajectory_id"],
            "metrics":criterion["3"],"threshold_metrics":criterion,"reference_diagnostics":rank_diagnostics(raw["decisions"],ref),
            "goal_candidate_coverage_3m":goal_candidate_coverage(sim,raw["decisions"],goals[eid]["goals"][0]["position"]),
            "arrivals":arrivals(raw,cfg["evidence"]["arrival_m"])}


def write_table(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, rows):
    by_threshold={}
    rank_prompts=[d["scoring"] for r in rows for d in r["decisions"] if d["scoring"]["mode"]=="qwen_logits"]
    retrievals=[r["semantic_retrieval"] for r in rows if r.get("semantic_retrieval")]
    sums=lambda name, field:sum(r[name][field] for r in rows)
    for radius in ("3","0.75"):
        fields=("sr","spl","ne_m","osr","ndtw","sdtw","path_m","wrong_stop","collision_count")
        by_threshold[radius]={field:mean(values) if (values:=[r["threshold_metrics"][radius][field]
                       for r in rows if r["threshold_metrics"][radius][field] is not None]) else None for field in fields}
        by_threshold[radius]["wrong_stop_count"]=sum(r["threshold_metrics"][radius]["wrong_stop"] for r in rows)
    eligibility=sums("reference_diagnostics","eligible_decisions")
    offered=sums("reference_diagnostics","correct_direction_offered")
    selected=sums("reference_diagnostics","correct_direction_selected")
    summary={"navigation_policy":rows[0].get("navigation_policy","extended"),"episodes":len(rows),"threshold_metrics":by_threshold,
             "candidate_recall":offered/max(1,eligibility),"correct_selection_given_offered":selected/max(1,offered),
             "eligible_decisions":eligibility,"offered_decisions":offered,"selected_decisions":selected,
             "arrivals":{k:sums("arrivals",k) for k in ("attempted_movement","attempted_known","arrived_movement","arrived_known")},
             "total_input_tokens":sums("llm","input_tokens"),"total_model_seconds":sums("llm","compute_seconds"),
             "total_episode_seconds":sum(r.get("seconds",0.) for r in rows),
             "model_calls":sum(x.get("calls",1) for x in rank_prompts),"rank_calls":len(rank_prompts),
             "unmoved_stop_reviews":sum("stop_review" in x for x in rank_prompts),
             "unmoved_stop_review_changes":sum(x["stop_review"]["initial_id"]!=x["stop_review"]["final_id"]
                    for x in rank_prompts if "stop_review" in x),
             "unmoved_stop_review_errors":sum(x["stop_review"]["status"]=="error"
                    for x in rank_prompts if "stop_review" in x),
             "executed_structural_portals":sum(e["type"]=="cross_portal" and "portal" in e
                    for r in rows for m in r.get("history",{}).get("movements",[]) for e in m["events"]),
             "embedding_calls":sums("embedding","calls"),
             "embedding_input_tokens":sums("embedding","input_tokens"),
             "embedding_compute_seconds":sums("embedding","compute_seconds"),
             "retrieval_errors":sum(r["status"]=="error" for r in retrievals),
             "retrieval_no_matches":sum(r["status"]=="ok" and not r["matches"] for r in retrievals),
             "input_tokens_per_model_decision":mean(x["input_tokens"] for x in rank_prompts) if rank_prompts else 0,
             "seconds_per_model_decision":mean(x["seconds"] for x in rank_prompts) if rank_prompts else 0,
             "gpt_calls":sum(r.get("gpt_calls",0) for r in rows),
             "live_semantic_scans":sum(len(r.get("live_semantics",{}).get("scans",[])) for r in rows),
             "live_semantic_entities":sum(len(r.get("live_semantics",{}).get("entities",{})) for r in rows),
             "live_semantic_new_nodes":sum(len(r.get("live_semantics",{}).get("nodes",{})) for r in rows),
             "live_semantic_matched_observations":sum(len(scan.get("matched",[])) for r in rows for scan in r.get("live_semantics",{}).get("scans",[])),
             "live_semantic_unanchored_observations":sum(len(scan.get("unanchored",[])) for r in rows for scan in r.get("live_semantics",{}).get("scans",[])),
             "live_semantic_detector_errors":sum(bool(r.get("live_semantics",{}).get("detector_error")) for r in rows),
             "terminal":dict(Counter(r["terminal"] for r in rows)),
             "resolutions":dict(Counter(d.get("resolution","v2") for r in rows for d in r["decisions"])),
             "replans":sum(d.get("result")=="replan" for r in rows for d in r["decisions"]),
             "execution_failures":dict(Counter(d["result"] for r in rows for d in r["decisions"]
                                               if d["result"] not in {"arrived","stop","replan","budget","scanned","target_observed"}))}
    coverage=[r["goal_candidate_coverage_3m"] for r in rows if "goal_candidate_coverage_3m" in r]
    if coverage:
        summary["goal_candidate_coverage_3m"]={k:sum(c[k] for c in coverage) for k in coverage[0]}
    rankings=[d["candidate_ranking"] for r in rows for d in r["decisions"] if d.get("candidate_ranking") is not None]
    if rankings:
        summary["candidate_ranker"]={"protocol":rankings[0]["protocol"],"calls":len(rankings),
             "pool_mean":mean(r["pool_size"] for r in rankings),"seconds_mean":mean(r["seconds"] for r in rankings)}
    supplements=[r for r in rankings if "base_action_count" in r]
    if supplements:
        summary["candidate_supplement"]={"calls":len(supplements),
              "errors":sum("error" in r for r in supplements),
              "base_actions_mean":mean(r["base_action_count"] for r in supplements),
              "added_mean":mean(len(r["supplement_goals"]) for r in supplements),
              "added_counts":dict(Counter(len(r["supplement_goals"]) for r in supplements)),
              "seconds_total":sum(r["seconds"] for r in supplements),
              "pool_prepare_seconds_total":sum(r.get("pool_prepare_seconds",0.) for r in supplements),
              "retrieval_seconds_total":sum(r.get("score_seconds",0.) for r in supplements),
              "selected_prepare_seconds_total":sum(r.get("selected_prepare_seconds",0.) for r in supplements)}
    write_json(out/"summary.json",summary)
    csv_rows=[]
    for r in rows:
        entry={"id":r["episode_id"],"terminal":r["terminal"]}
        for radius,row in r["threshold_metrics"].items():
            entry.update({f"{k}@{radius}m":v for k,v in row.items()})
        csv_rows.append({**entry,**r["reference_diagnostics"],**r["arrivals"],**r["llm"]})
    write_table(out/"metrics.csv",csv_rows)


def validate_frozen_map(data, policy, allow_legacy=False, *, allow_coarse=False):
    """Require the original reference-free gates for all runs.

    Explicit legacy compatibility is confined to historical single-layer maps;
    never waive the elevation connector requirement for multi-layer maps.
    """
    audit=data.get("exploration_audit") or {}
    source=data["source"]
    handoff=source.get("coarse_review_handoff") or {}
    labeling=source.get("instance_labeling") or {}
    coarse=(allow_coarse and policy=="map_only" and data.get("schema_version")==7
            and handoff.get("mode")=="experimental" and handoff.get("semantic_complete") is False
            and handoff.get("native_validation_errors")==0 and labeling.get("coarse_experimental") is True
            and source.get("region_partition_protocol")==GLOBAL_REGION_PROTOCOL
            and (data.get("region_refinement") or {}).get("protocol")==GLOBAL_REGION_PROTOCOL)
    if (not audit.get("ready") or audit.get("reference_used") is not False
            or source.get("uses_reference_geometry") is not False
            or source.get("task_mapping_protocol")!="task_integrated_semantic_then_global_v3"
            or (source.get("whole_map_review_mode")!="gpt" and not coarse)
            or audit.get("completion_claim")!="task_integrated_then_global_sensor_evidence_only"
            or data["settings"].get("geometry_mode")!="sensor_connected"):
        raise ValueError("evaluation requires a GPT-reviewed reference-free sensor-connected map")
    geometry=data["geometry"]
    floors=data["floor_maps"]
    current=(data.get("schema_version")==7 and
             source.get("elevation_connector_protocol")==ELEVATION_CONNECTOR_PROTOCOL)
    legacy=(policy=="map_only" and allow_legacy and data.get("schema_version") in {3,7}
            and source.get("elevation_connector_protocol") is None and len(floors)==1
            and "verified_links" in floors[0] and not floors[0].get("cross_layer_links")
            and not geometry.get("elevation_connectors")
            and all(n.get("floor")==floors[0]["id"] and not n.get("elevation_connections")
                    for n in geometry["nodes"].values()))
    if not (current or (legacy and not coarse)):
        raise ValueError("evaluation requires paired elevation anchors; historical single-layer maps "
                         "require --navigation-policy map_only --allow-legacy-flat-map")
    assert_connected_graph(geometry["nodes"],geometry["edges"],data["decision_graph"])
    if coarse or source.get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL or source.get("region_refinement_protocol"):
        audit_region_connectivity(data)
    if coarse and source.get("whole_map_review_mode")!="gpt":
        return "coarse_experimental"
    return "current" if current else "historical_single_layer"


def policy_protocol(policy):
    extended=policy=="extended"
    return {"navigation_policy":policy,"v3_high_level_selection":"raw_logit_argmax",
            "semantic_retrieval":"cpu_embedding_map_and_detector_vocabulary_v1" if extended else ORDERED_RETRIEVAL_PROTOCOL,
            "live_perception":"instruction_wide_pose_throttled_instance_overlay_v2" if extended else "disabled",
            "decision_history":"sampled_earlier_and_recent_executed_facts" if extended else "historical_recent_executed_facts",
            "visual_decision":"current_rgb_only",
            "executed_portal_history":"observed_region_transition_and_geometry_v1" if extended else "historical_route_evidence",
            **({"semantic_confidence":"explicit_v2",
                "unmoved_stop_review":"disabled",
                "entity_binding":ENTITY_BINDING_PROTOCOL} if not extended else {}),
            "scan_action":extended}


def main(argv=None):
    with ExitStack() as stack:
        return _evaluate(argv, stack)


def _evaluate(argv, supplement_stack):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/main.json")
    p.add_argument("--map",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--weights",help="Override Qwen weights")
    p.add_argument("--all-scene-tasks",action="store_true",
                   help="Evaluate every episode for the scene in the configured split, including mapping episodes")
    p.add_argument("--modes",nargs="+",choices=["full","compact"],default=["compact","full"])
    p.add_argument("--navigation-policy",choices=["map_only","extended"],default="map_only",
                   help="Default: frozen map + current RGB only; extended restores all experimental modules")
    p.add_argument("--allow-legacy-flat-map",action="store_true",help="Explicitly allow historical single-layer frozen maps for map-only comparisons")
    p.add_argument("--allow-coarse-experimental-map",action="store_true",
                   help="Run map-only evaluation of a coarse experimental handoff with visually reviewed regions")
    candidates=p.add_mutually_exclusive_group()
    candidates.add_argument("--candidate-ranker", metavar="MODEL_DIR", help="Experimental frozen Ettin-17M CPU candidate ranker (map_only only)")
    candidates.add_argument("--candidate-supplement", metavar="MODEL_DIR", help="Experimental additive tiny CPU candidate retrieval (map_only only)")
    p.add_argument("--candidate-supplement-model",choices=SUPPLEMENT_MODELS,default=None)
    p.add_argument("--candidate-supplement-strategy", choices=["full","clauses"], default=None)
    p.add_argument("--candidate-supplement-gap",type=float,default=None,help="Relative score gap; zero selects at most one point per query")
    p.add_argument("--episode-ids", nargs="+", help="Exact subset of the configured split")
    p.add_argument("--progress-aware", action="store_true", help="Trace turns and portals and guard against premature STOP")
    args=p.parse_args(argv)
    if args.progress_aware and args.navigation_policy != "map_only":
        p.error("--progress-aware is only for the map_only RGB policy")
    if not args.candidate_supplement and (args.candidate_supplement_model is not None or args.candidate_supplement_strategy is not None or args.candidate_supplement_gap is not None):
        p.error("supplement strategy/gap requires --candidate-supplement")
    if args.candidate_supplement_gap is not None and not 0 <= args.candidate_supplement_gap <= 1:
        p.error("supplement gap must be in [0,1]")
    if (args.candidate_ranker or args.candidate_supplement) and args.navigation_policy != "map_only":
        p.error("learned candidate selection requires --navigation-policy map_only")
    cfg=read_json(args.config)
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    data=read_json(args.map)
    floors=[Floor.load(row) for row in data["floor_maps"]]
    assets=scene(cfg)
    split=read_json(Path(data["capture_root"])/"split.json")
    if (data["source"]["scene_identity"]!=assets.identity() or split["scene"]!=cfg["scene"]
            or not args.all_scene_tasks and len(split["evaluation"])!=cfg["evaluation_tasks"]):
        raise ValueError("evaluation split or scene differs from frozen map")
    capture_config=read_json(Path(data["capture_root"])/"config.json")
    if capture_config["protocol"]!=cfg.get("protocol") or capture_config["sensors"]!=cfg["sensors"]:
        raise ValueError("evaluation must use the capture's declared official sensor profile")
    if args.all_scene_tasks:
        mapping = split["mapping"] if cfg["dataset_split"] == split["split"] else []
        split = all_scene_episodes(cfg, mapping)
    if args.episode_ids:
        from .pilot import selected_episodes
        rows = selected_episodes(split["evaluation"], args.episode_ids)
        ids = {row["id"] for row in rows}
        split = {**split, "evaluation": rows, "selection": "explicit subset",
                 "mapping_episode_ids_in_evaluation": sorted(ids & {str(r["id"]) for r in split["mapping"]})}
    map_compatibility=validate_frozen_map(data,args.navigation_policy,args.allow_legacy_flat_map,
                                         allow_coarse=args.allow_coarse_experimental_map)
    if args.weights:
        cfg["student"]["weights"]=args.weights
    candidate_ranker=EttinRanker(args.candidate_ranker) if args.candidate_ranker else None
    candidate_supplement = None
    if args.candidate_supplement:
        name = args.candidate_supplement_model or "blink-8m-int8"
        gap = DEFAULT_GAP if args.candidate_supplement_gap is None else args.candidate_supplement_gap
        strategy = args.candidate_supplement_strategy or "clauses"
        if name == "blink-8m-int8" and find_spec("model2vec") is None:
            encoder = supplement_stack.enter_context(ModelWorker(cfg["student"]["model_python"], "blink-supplement",
                                                       args.candidate_supplement, root/"blink-worker.log"))
            candidate_supplement = WorkerBlinkSupplement(encoder, gap=gap, strategy=strategy)
        else:
            candidate_supplement = load_supplement(name, args.candidate_supplement, gap=gap, strategy=strategy)
    immutable(root/"protocol.json",{"settings":cfg,"source":runtime(),"map_sha256":file_digest(args.map),
                                    "split":split,"radii_m":list(RADII),
                                    **policy_protocol(args.navigation_policy),"map_compatibility":map_compatibility,
                                    **({"instruction_progress": "travel_and_openings_v1",
                                        "v3_high_level_selection": "eligible_logit_argmax",
                                        "executed_portal_history": "observed_region_transition_and_geometry_v1"}
                                       if args.progress_aware else {}),
                                    **({"candidate_ranker":candidate_ranker.meta} if candidate_ranker is not None else {}),
                                    **({"candidate_supplement":candidate_supplement.meta} if candidate_supplement is not None else {}),
                                    "geometry_mode":data["settings"]["geometry_mode"],
                                    "region_refinement_protocol":data["source"].get("region_refinement_protocol"),
                                    "region_naming_protocol":data["source"].get("region_naming_protocol"),
                                    "region_partition_protocol":data["source"].get("region_partition_protocol"),
                                    "landmark_hierarchy_protocol":data["source"].get("landmark_hierarchy_protocol"),
                                    "local_object_activation_m":cfg["evidence"].get("local_object_activation_m",LOCAL_OBJECT_ACTIVATION_M)
                                        if args.navigation_policy=="map_only" and data["source"].get("landmark_hierarchy_protocol")==LANDMARK_HIERARCHY_PROTOCOL else None})
    goals={str(r["episode_id"]):r for r in annotation(cfg["annotation"])["episodes"]}
    references=annotation(cfg["reference"])
    missing = {row["id"] for row in split["evaluation"]} - references.keys()
    if missing:
        raise ValueError(f"official reference trajectories missing for {sorted(missing)}")
    with ExitStack() as stack:
        worker=stack.enter_context(ModelWorker(
            cfg["student"]["model_python"], "qwen-rank", cfg["student"]["weights"],
            root/"worker.log", timeout=180, startup_timeout=900))
        sim=stack.enter_context(Habitat(assets.path,cfg["seed"],cfg["gpu"],sensors=cfg["sensors"]))
        detector=None
        if args.navigation_policy=="extended" and cfg.get("live_semantics",{}).get("enabled",True):
            detector=stack.enter_context(open_detector(cfg["mapping"],root/"live-detector.log"))
            immutable(root/"live-detector.json", detector.meta)
        search=None
        if args.navigation_policy=="extended":
            settings=cfg["embedding"]
            weights=Path(settings["weights"])
            if not weights.is_dir():
                raise FileNotFoundError(f"Missing text encoder {weights}; run scripts/download_models.sh")
            encoder=stack.enter_context(ModelWorker(cfg["student"]["model_python"],"text-embed",weights,root/"embedding-worker.log",timeout=180))
            vocabulary=prompt_vocabulary(cfg["mapping"], [], {}) if detector is not None else []
            search=EmbeddingSearch(encoder,data,vocabulary,settings)
            immutable(root/"embedding.json",{**encoder.meta,"index_rows":len(search.rows),
                                            "detector_vocabulary_size":len(vocabulary),
                                            "index_calls":search.calls,"index_input_tokens":search.tokens})
            # Timing is not part of the immutable experiment identity.
            write_json(root/"embedding-index-timing.json",{"seconds":search.model_seconds})
        immutable(root/"model.json", worker.meta)
        for mode in args.modes:
            out=root/mode
            with locked(out):
                rows=[]
                # Each episode JSON remains an atomic recovery checkpoint.
                # Avoid reserializing the entire growing trajectory archive on
                # every task (quadratic I/O); summary and CSV still update live.
                try:
                    for episode in split["evaluation"]:
                        eid=episode["id"]
                        target=out/"episodes"/f"{eid}.json"
                        if target.is_file():
                            row=read_json(target)
                        else:
                            run=navigate(sim,task_from(episode),data,floors,cfg,worker,mode,detector,out/"live_semantics"/eid,search=search,policy=args.navigation_policy,candidate_ranker=candidate_ranker,candidate_supplement=candidate_supplement,
                                         **({"progress_aware": True} if args.progress_aware else {}))
                            row=per_episode(sim,run,episode,goals,references,cfg)
                            write_json(target,row)
                        rows.append(row)
                        summarize(out,rows)
                        print(f"{mode:8} {eid} {row['terminal']:24} SR3={row['metrics']['sr']} calls={row['llm']['calls']}",flush=True)
                finally:
                    if rows:
                        write_jsonl(out/"student_trajectories.jsonl",rows)


