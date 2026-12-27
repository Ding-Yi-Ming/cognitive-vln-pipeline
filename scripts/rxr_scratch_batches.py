"""Source-pure full passes over executable demonstrations and English paraphrases."""

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from c8_dual_batches import scene_records
from keypoint_alignment import (
    ALIGN_WEIGHT, FORK_WEIGHT, cross_heading_goals, decision_alignment, fork_loss, fork_prefix, history_loss,
    history_pairs, select_anchor_routes,
)
from keypoint_supervision import (
    COUNT_WEIGHT,
    FUTURE_WEIGHT,
    OverBudget,
    branch_loss,
    destination_columns,
    inputs,
    loss,
    prepare,
    targets,
    training_decisions,
)
from rxr_fit_pool import POOL, REFERENCES, jobs, read
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

GOAL_WEIGHT = 0.25
BATCH = 8
MAX_STATES = 256
MAX_STATE_POINTS = 120_000
TEXT_WEIGHT = 0.1
TEMPERATURE = 0.1


@dataclass
class Pool:
    demos: dict
    texts: dict
    routes: dict
    starts: dict
    over_budget: dict = field(default_factory=dict)
    forks: dict = field(default_factory=dict)
    normalized: dict = field(default_factory=dict)
    raw_starts: dict = field(default_factory=dict)
    corrections: dict = field(default_factory=dict)
    continuations: dict = field(default_factory=dict)
    feedback_rollouts: int = 2


def route_regions(c, scene, graph):
    path = Path(c["data"]["memory_root"]) / (scene + ".pt")
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    ptr, rows = data["node_region_ptr"].tolist(), data["node_region_rows"].tolist()
    if (data["node_ids"] != graph.ids or len(ptr) != len(graph.ids) + 1
            or ptr[0] != 0 or ptr[-1] != len(rows)):
        raise ValueError("Training route and region index disagree")
    return [tuple(sorted(rows[a:b])) for a, b in zip(ptr, ptr[1:])]


def load_training(folder, manifest, c):
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph
    from cognitive_vln.map_policy.rollout import Start

    sources = set(manifest["diagnostic"])
    if not sources or not sources <= {"rxr", "r2r"}:
        raise ValueError("Unknown training sources")
    result = {name: Pool({}, {}, defaultdict(list), {}) for name in sorted(sources)}
    coverage = read(POOL / "coverage.json")
    if not REFERENCES.is_file():
        raise FileNotFoundError("Run scripts/prepare_keypoint_references.py under Habitat first")
    references = read(REFERENCES)
    if set(references) != set(manifest["train"]):
        raise ValueError("Verified route building split changed")
    selected = {k: set(map(tuple, v)) for k, v in manifest["diagnostic"].items()}
    raw_counts = defaultdict(int)
    goal_nodes = {}
    for number, scene in enumerate(manifest["train"], 1):
        graph = GeometryGraph.load(c, scene)
        cache = {}
        segments = {}
        for seg, trace, live in scene_records(POOL, scene):
            if ("rxr" if seg.eid.startswith("rxr/") else "r2r") not in sources:
                continue
            if trace["first_stop"] + 1 != len(seg.samples):
                raise ValueError("Mismatched terminal boundary")
            segments[seg.eid] = seg, trace["nodes"], live
        verified = {i: r for i, r in references[scene].items()
                    if ("rxr" if i.startswith("rxr/") else "r2r") in sources}
        if verified.keys() != segments.keys():
            raise ValueError("Verified routes and training examples disagree")
        episodes = [(src, e) for src, e in jobs(scene) if src in sources]
        chosen = select_anchor_routes(graph, route_regions(c, scene, graph), verified, episodes)
        f = folder / "data/words" / f"train-{scene}.pt"
        extra = (
            torch.load(f, map_location="cpu", mmap=True, weights_only=True)
            if f.exists()
            else {}
        )
        extra = {
            i: value for i, value in extra.items()
            if ("rxr" if i.startswith("rxr/") else "r2r") in sources
        }
        for src, e in episodes:
            i = e["id"]
            p = result[src]
            if (
                i in p.texts
                or (i in segments) == (i in extra)
                or (src == "rxr") != i.startswith("rxr/")
                or scene != e["scene"]
            ):
                raise ValueError("Overlapping batches, sources or roles")
            if i in segments:
                seg, full_route, eligible = segments.pop(i)
                if len(seg.events) != len(seg.samples) or any(
                    r["t"] != j
                    or bool(r["label"]["stop"]) != (j == len(seg.samples) - 1)
                    for j, r in enumerate(seg.samples)
                ):
                    raise ValueError("Incomplete prefix or repeated STOP")
                raw_counts[src] += len(seg.samples)
                try:
                    ref = verified[i]
                    p.demos[i] = prepare(seg, graph, cache, full_route, reference=ref,
                                         alternative=chosen.get(i))
                    p.raw_starts[i] = tuple(e["start"])
                    if i in chosen:
                        p.normalized[i] = chosen[i]["saved"]
                except OverBudget as exc:
                    # Keep its text in the paraphrase group. Never truncate the
                    # demonstration or teach STOP at the last affordable point.
                    p.over_budget[i] = exc.edges
                end = full_route[-1]
                key = (src, scene, tuple(e["goal"]))
                if goal_nodes.setdefault(key, end) != end:
                    raise ValueError("Inconsistent map endpoint for a shared destination")
                words = seg.words
                if (scene, i) in selected[src]:
                    if not eligible or i not in p.demos:
                        raise ValueError(
                            "Training diagnostic requires an executable start"
                        )
                    p.starts.setdefault(scene, []).append(
                        Start(i, seg.samples[0]["start"], e["rotation"], words)
                    )
            else:
                text, words = extra.pop(i)
                if text != e["text"]:
                    raise ValueError("Incorrect supplemental instruction")
            if words.requires_grad or not len(words) or words.size(1) != 768:
                raise ValueError("Incorrect frozen word features")
            p.texts[i] = words
            p.routes[scene, str(e["trajectory"])].append(i)
        if segments or extra:
            raise ValueError("Unmatched inputs")
        if number == 1 or number % 10 == 0:
            print(
                "verified keypoint labels",
                number,
                "/",
                len(manifest["train"]),
                flush=True,
            )
    for src, p in result.items():
        print("anchor routes", src, len(p.normalized), "decisions saved",
              sum(p.normalized.values()), flush=True)
        count = coverage["counts"][src]
        if (
            len(p.texts)
            != sum(
                v["instructions"]
                for k, v in manifest["languages"].items()
                if (k == "r2r-en") == (src == "r2r")
            )
            or len(p.demos) + len(p.over_budget) != count["demos"]
            or raw_counts[src] != count["steps"]
            or {
                (scene, start.eid)
                for scene, starts in p.starts.items()
                for start in starts
            }
            != selected[src]
            or sum(map(len, p.starts.values())) != len(manifest["diagnostic"][src])
            or any(len(ids) < 2 for ids in p.routes.values())
        ):
            raise ValueError("Incomplete training or diagnostic coverage")
        print(
            "pool",
            src,
            len(p.texts),
            len(p.demos),
            len(p.routes),
            "tails restored",
            sum(d.terminal_start < len(d.route)-1 for d in p.demos.values()),
            "arrivals",
            sum(len(d.samples) for d in p.demos.values()),
            "over budget (text only)",
            len(p.over_budget),
            "decisions",
            sum(1 + d.cost[0] for d in p.demos.values()),
        )
    return result


def schedule(pool, seed):
    """Shuffle building batches globally. Distribute route groups over the same updates."""
    rng = random.Random(seed)
    scenes = defaultdict(list)
    for i, seg in pool.demos.items():
        scenes[seg.scene].append(i)
    batches = []
    for s, ids in sorted(scenes.items()):
        rng.shuffle(ids)
        # Avoid tiny final batches that would overweight a single instruction.
        n = math.ceil(len(ids) / BATCH)
        batches.extend(ids[j::n] for j in range(n))
    rng.shuffle(batches)
    routes = list(pool.routes)
    rng.shuffle(routes)
    n = len(batches)
    if len(routes) < 2 * n:
        raise ValueError("Need multiple route labels per text batch")
    return [
        (ids, [pool.routes[r] for r in routes[j::n]]) for j, ids in enumerate(batches)
    ]


def joint_schedule(pools, seed):
    """Interleave complete passes, preserving each source's batch order."""
    if set(pools) != {"r2r", "rxr"}:
        raise ValueError("Expected both English training sources")
    r2r = schedule(pools["r2r"], seed)
    rxr = schedule(pools["rxr"], f"{seed}/rxr")
    if not r2r or not rxr:
        raise ValueError("Both sources must contribute updates")
    combined = []
    # Merge by fractional progress so neither source has a long tail of updates.
    for name, batches in (("r2r", r2r), ("rxr", rxr)):
        combined.extend(((i + 0.5) / len(batches), name, batch)
                        for i, batch in enumerate(batches))
    return [(name, batch) for _, name, batch in sorted(combined)]


def training_probes(info, roster, pools, count):
    """Only sample demonstrations that the optimizer actually receives."""
    from cognitive_vln.map_policy.rollout import Start
    from keypoint_train_probes import expanded_manifest

    online = [(src, scene, i) for src, scene, i in roster["online"]
              if src in pools and i in pools[src].demos]
    result = expanded_manifest(info, {"online": online}, count)
    for source, pool in pools.items():
        starts = defaultdict(list)
        for scene, eid in result["diagnostic"][source]:
            demo = pool.demos[eid]
            if demo.scene != scene:
                raise ValueError("Training probe building mismatch")
            pose = demo.samples[0]
            starts[scene].append(Start(eid, demo.route[0], pose["initial_rotation"], demo.words))
        pool.starts = dict(starts)
    return result


def contrastive(summary, labels):
    """Other English instructions on the same trajectory are the positives."""
    features = F.normalize(summary.float(), dim=-1)
    logits = features @ features.T / TEMPERATURE
    diag = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    same = labels[:, None] == labels[None, :]
    if not (same & ~diag).any(1).all() or not (~same).any(1).all():
        raise ValueError("Missing positive or negative route")
    scores = logits.masked_fill(diag, -torch.inf)
    return (
        scores.logsumexp(1) - scores.masked_fill(~same, -torch.inf).logsumexp(1)
    ).mean()


def text_alignment(net, pool, groups, device):
    rows = [(k, pool.texts[i]) for k, g in enumerate(groups) for i in g]
    labels = torch.tensor([k for k, _ in rows], device=device)
    tokens = pad_sequence([t for _, t in rows], batch_first=True).to(device)
    mask = (
        torch.arange(tokens.size(1), device=device)[None, :]
        < torch.tensor([len(t) for _, t in rows], device=device)[:, None]
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, summary = net.reader.language(tokens, mask)
    alignment = contrastive(summary, labels)
    return alignment


def chunks(segments, points=1):
    """Bound activation memory, preserving every complete sequence and optimizer batch."""
    rows = []
    size = 0
    limit = min(MAX_STATES, MAX_STATE_POINTS // points)
    for seg in segments:
        if rows and size + len(seg.samples) > limit:
            yield rows
            rows = []
            size = 0
        rows.append(seg)
        size += len(seg.samples)
    if rows:
        yield rows


def update(net, maps, pool, batch, opt, check, *, trials=None, stops=None, online=False):
    from keypoint_policy import PATH_FEATURES

    ids, groups = batch
    scene = pool.demos[ids[0]].scene
    if any(pool.demos[i].scene != scene for i in ids) or scene not in maps.allowed:
        raise ValueError("Invalid training building")
    base = maps.memories[scene]
    graph = maps.graphs[scene] if check else None
    segments = [training_decisions(pool.demos[i], graph, trial=(trials or {}).get(i)) for i in ids]
    device = base.xyz.device
    opt.zero_grad(set_to_none=True)
    extra = {"replan_states": sum(len(s.samples) - 1 - pool.demos[s.eid].cost[0]
                                   for s in segments)}
    if online:
        from keypoint_feedback import grouped_feedback
        extra["feedback"] = grouped_feedback(net, maps, pool, ids, stops, check)
    if pool.corrections and any(i in pool.corrections for i in ids):
        from keypoint_dagger import train_corrections
        extra.update(train_corrections(net, maps, base, ids, pool, stops, check))
    stats = torch.zeros(15, device=device)
    same_count = distinct_count = heading_count = 0
    pair_count = paired_states = shared_arrivals = 0
    history_stats = stats.new_zeros(2)
    audits = []
    for items in chunks(segments, len(base.rows)):
        x = inputs(items, base)
        t = targets(items, base, pool.demos, trials, stops=stops)
        if stops is not None:
            t["destinations"] = destination_columns(items, base, stops)
        m = maps(base)
        if not m.local.requires_grad or not m.topology.requires_grad:
            raise ValueError("Missing gradients for map readout")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            encoded = net.encode(m)
            y = net(encoded, x)
            nll, route, future, count = loss(y, x, t, initial_goal_share=net.initial_goal_share)
        total = (
            nll + GOAL_WEIGHT * route + FUTURE_WEIGHT * future + COUNT_WEIGHT * count
        )
        objective = total.sum() / len(ids)
        same, different, goal_only = [], [], []
        pair_audit = []
        if stops is not None:
            if net.compare_routes and pool.raw_starts:
                goal_only = cross_heading_goals(
                    [pool.demos[s.eid] for s in items], stops, pool.raw_starts,
                )
                heading_count += len(goal_only)
            matched, same, different = decision_alignment(
                y, x, base, items, pool, stops, goal_only=goal_only,
            )
            fraction = len(items) / len(ids)
            stats[12] += matched.detach() * fraction
            same_count += len(same)
            distinct_count += len(different)
            objective = objective + ALIGN_WEIGHT * fraction * matched
            del matched
            pairs = history_pairs(items, different, pool, stops, base.index, net.navigation.budget)
            if pairs:
                # Read the very same map encoding for both instructions.
                swapped = inputs([p.alternate for p in pairs], base)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    alt = net(encoded, swapped)
                binary, area = history_loss(y.stop, alt, pairs, items, base, stops)
                costs = torch.stack((binary.sum(), area.sum())) / len(ids)
                objective = objective + ALIGN_WEIGHT * costs.sum()
                history_stats += costs.detach()
                pair_count += len(pairs)
                shared_arrivals += sum(p.shared_edge for p in pairs)
                paired_states += sum(len(p.alternate.samples) - p.after for p in pairs)
                if check:
                    for p, halt, goal in zip(pairs, binary.tolist(), area.tolist(), strict=True):
                        pair_audit.append(dict(
                            history=items[p.original].eid, instruction=p.alternate.eid,
                            shared_edge=p.shared_edge,
                            initial_rotation=list(p.alternate.samples[0]["initial_rotation"]),
                            after=p.after, return_edges=p.return_edges, stop_nll=halt, goal_nll=goal,
                            steps=[s["t"] for s in p.alternate.samples],
                            nodes=[int(u) for _, u in p.alternate.events],
                        ))
                del swapped, alt, binary, area, costs
        objective.backward()
        del objective, encoded
        with torch.no_grad():
            stats[:4] += torch.stack(
                [v.sum() for v in (nll, route, future, count)]
            ) / len(ids)
            length = t["length"]
            moving = t["plan_origin"]
            best = y.points.argmax(1)
            hits = (best[moving, None] == t["legal"]).any(1)
            predicted_branch = x["departure"][moving, best[moving]]
            desired_branch = t["legal"][:, 0]
            stats[4] += hits.sum()
            stats[5] += (length > 0).sum()
            stats[6] += len(length)
            stats[7] += (y.length.argmax(1) + 1 == length).sum()
            stats[8] += len(t["origin"])
            stats[10] += (~t["stop_mask"]).sum()
            stats[11] += (predicted_branch == desired_branch).sum()
            stats[13] += (best[moving, None] == t["efficient"]).any(1).sum()
            if stops is not None:
                sizes = torch.as_tensor(x["episode_sizes"], device=device)
                predicted = y.goal[sizes.cumsum(0) - sizes].argmax(1, keepdim=True)
                stats[14] += (predicted == t["destinations"]).any(1).sum()
        if check:
            expected = []
            for s, boundary in zip(items, t["terminal_start"], strict=True):
                demo = pool.demos[s.eid]
                if stops is not None:
                    outside = [i for i, u in enumerate(demo.route) if u not in stops[s.eid]]
                    if boundary != max(outside, default=-1) + 1:
                        raise ValueError("STOP boundary disagrees with the final approach")
                positions = [r["t"] for r in s.samples]
                if (positions[0] != 0 or positions[-1] != len(demo.route) - 1
                        or any(not i < j <= demo.end[i] for i, j in zip(positions, positions[1:]))):
                    raise ValueError("Unexecutable sampled keypoint history")
                expected.extend(demo.cost[i] for i in positions)
            legal = t["legal"]
            departures = x["departure"][moving]
            if (
                base.rows[desired_branch].tolist() != [
                    pool.demos[s.eid].route[r["t"] + 1]
                    for s in items for r in s.samples if r["options"]
                ]
                or ((departures.gather(1, legal.clamp_min(0)) != desired_branch[:, None])
                    & (legal >= 0)).any()
            ):
                raise ValueError("Branch targets disagree with the physical demonstration")
            branch_nll = branch_loss(y.points.detach()[moving].log_softmax(1), departures, legal)
            if (
                y.current.tolist()
                != [row["node"] for item in items for row in item.samples]
                or length.tolist() != expected
                or not torch.isfinite(total).all()
                or not x["geodesic"][x["accessible"]].isfinite().all()
                or not torch.equal(y.goal.isfinite(), x["accessible"])
                or not torch.equal(
                    y.points.isfinite(),
                    x["accessible"] & (base.rows[None] != y.current[:, None]),
                )
                or not torch.equal(
                    y.scores(t["origin"], t["horizon"]).isfinite(),
                    x["accessible"][t["origin"]] & (
                        (t["horizon"][:, None] != 0)
                        | (base.rows[None] != y.current[t["origin"], None])
                    ),
                )
                or base.rows[t["goal"]].tolist()
                != [s.samples[-1]["node"] for s in items for _ in s.samples]
                or len(t["origin"]) != sum(expected)
                or not y.goal.gather(1, t["goal"][:, None]).isfinite().all()
                or t["stop_mask"].tolist() != [
                    r["t"] < boundary or not r["options"]
                    for s, boundary in zip(items, t["terminal_start"], strict=True) for r in s.samples
                ]
                or any(
                    tuple(u for _, u in s.events[:r["t"] + 1]) != pool.demos[s.eid].route[:r["t"] + 1]
                    for s in items for r in s.samples
                )
                or set(x) & {"goal", "length", "options", "legal", "efficient", "route", "cost", "stop_mask", "preference"}
            ):
                raise ValueError("Invalid keypoint sequence, history, point or STOP")
            audits.append({
                "ids": [s.eid for s in items],
                "matched": same,
                "contrasted": different,
                "goal_only": goal_only,
                "initial_goal_share": net.initial_goal_share,
                "history_pairs": pair_audit,
                "terminal_start": t["terminal_start"],
                "anchor_end": [pool.demos[s.eid].terminal_start for s in items],
                "stop_mask": t["stop_mask"].tolist(),
                "current": y.current.tolist(),
                "progress": [r["t"] for s in items for r in s.samples],
                "goal": base.rows[t["goal"]].tolist(),
                "valid_goals": ([base.rows[cols[cols >= 0]].tolist()
                                  for cols in t["destinations"]] if stops is not None else []),
                "remaining": length.tolist(),
                "origin": t["origin"].tolist(),
                "horizon": t["horizon"].tolist(),
                "legal": t["legal"].tolist(),
                "efficient": t["efficient"].tolist(),
                "preference": t["preference"].tolist(),
                "expected_first_edge_to": base.rows[desired_branch].tolist(),
                "predicted_first_edge_to": base.rows[predicted_branch].tolist(),
                "branch_nll": branch_nll.detach().tolist(),
                "joint_states": t["plan_states"],
                "joint_edges": [layer.size(1) for layer in t["plan_layers"]],
                "point_counts": x["accessible"].sum(1).tolist(),
                "history": [[u for _, u in s.events[:r["t"] + 1]] for s in items for r in s.samples],
                "input_fields": sorted(x),
            })
        del y, m, x, t
    # Extra training-only queries share the optimizer step. They never split
    # a demonstrated GO, change the STOP target or dictate execution distance.
    prefixes = [fork_prefix(pool.demos[i], t) for i in ids for t in pool.forks.get(i, ())]
    fork_stats = stats.new_zeros(2)
    fork_checks = []
    for part in chunks(prefixes, len(base.rows)):
        x = inputs(part, base)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(net.encode(maps(base)), x)
        area, exit_nll = fork_loss(y, x, part, base, pool.demos, stops)
        costs = torch.stack((area.sum(), exit_nll.sum())) / len(ids)
        (FORK_WEIGHT * costs.sum()).backward()
        fork_stats += costs.detach()
        if check:
            for item, goal_nll, edge_nll in zip(part, area.tolist(), exit_nll.tolist(), strict=True):
                end = item.samples[-1]["t"]
                fork_checks.append(dict(
                    eid=item.eid, decisions=[s["t"] for s in item.samples],
                    history=[int(node) for _, node in item.events],
                    exit=int(pool.demos[item.eid].route[end+1]),
                    goal_nll=goal_nll, edge_nll=edge_nll,
                ))
        del x, y, costs, area, exit_nll
    if groups:
        alignment = text_alignment(net, pool, groups, device)
        (TEXT_WEIGHT * alignment).backward()
        stats[9] = alignment.detach()
    norms = [
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        for m in (net, maps)
    ]
    result = dict(
        zip(
            (
                "action",
                "route",
                "future",
                "count",
                "point_hits",
                "go_labels",
                "decisions",
                "length_hits",
                "forecast_labels",
                "text",
                "ignored_early_stops",
                "branch_hits",
                "alignment",
                "efficient_hits",
                "start_goal_hits",
                "policy_norm",
                "map_norm",
            ),
            torch.cat([stats, torch.stack(norms)]).tolist(),
            strict=True,
        )
    )
    result.update(extra, same_pairs=same_count, different_pairs=distinct_count,
                  cross_heading_goals=heading_count)
    result["history_pairs"] = pair_count
    result["shared_arrivals"] = shared_arrivals
    result["history_states"] = paired_states
    result["history_stop_loss"], result["history_goal_loss"] = history_stats.tolist()
    result["fork_count"] = len(prefixes)
    result["fork_area_loss"], result["fork_exit_loss"] = fork_stats.tolist()
    if check:
        result["fork_checks"] = fork_checks
        if net.navigation.descriptions is not None:
            gradient = net.navigation.descriptions.weight.grad
            result["description_gradients"] = {
                name: part.float().norm().item()
                for name, part in zip(("objects", "rooms"), gradient.chunk(2, dim=1), strict=True)
            }
        evidence = net.navigation.evidence.project.weight
        result["evidence_gradient"] = evidence.grad.float().norm().item()
        if not (0 < result["evidence_gradient"] < math.inf):
            raise ValueError("Invalid gradient for destination evidence")
        before_evidence = evidence.detach().clone()
        gate = net.navigation.update_plan
        result["plan_update_gradients"] = gate.context.weight.grad.float().norm(dim=1).tolist()
        path_grad = net.navigation.geometry[0].weight.grad[:, -PATH_FEATURES:]
        result["path_gradient_norm"] = path_grad.float().norm().item()
        if not (0 < result["path_gradient_norm"] < math.inf):
            raise ValueError("Path features received no valid gradient")
        grounding = net.navigation.grounding
        result["grounding_gradients"] = {
            name: sum(p.grad.float().square().sum().item() for p in layer.parameters() if p.grad is not None) ** 0.5
            for name, layer in (("attention", grounding.words), ("fusion", grounding.fuse), ("normalization", grounding.norm))
        }
        groups = {
            **net.groups(),
            "map_encoder": (maps.model,),
            "projection": (maps.projection,),
        }
        before = {}
        for name, layers in groups.items():
            grad = [
                p for layer in layers for p in layer.parameters() if p.grad is not None
            ]
            if not grad or not any(p.grad.abs().max().item() > 0 for p in grad):
                raise ValueError("No gradient in " + name)
            before[name] = [(p, p.detach().clone()) for p in grad]
    opt.step()
    if check:
        if torch.equal(before_evidence, evidence):
            raise ValueError("Destination evidence was not updated")
        for name, params in before.items():
            if not torch.stack(
                [p.isfinite().all() for p, _ in params]
            ).all() or not any(not torch.equal(p, v) for p, v in params):
                raise ValueError("Missing or invalid update in " + name)
        result.update(
            scene=scene,
            ids=ids,
            changed=list(before),
            sampled_steps=[[x["t"] for x in s.samples] for s in segments],
            supervision=audits,
        )
    return result
