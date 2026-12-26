"""Isolated counterfactuals on a frozen checkpoint. Never used for training or ranking."""
import ast
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path

import torch
from keypoint_wait import exit_if_paused
from keypoint_model import initialize
from keypoint_paths import shortest_path, teaching_plan
from keypoint_rollout import execute
from keypoint_supervision import inputs, pose
from train_k4 import restore

from cognitive_vln.map_policy.config import read, write
from cognitive_vln.map_policy.dataset import Segment
from cognitive_vln.map_policy.rollout import ValidationRollout, initialize as begin


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def clause(text, annotations, anchors, offsets):
    """Find an annotated interior boundary using an exact token alignment."""
    if len(annotations["path"]) != len(anchors):
        return None
    i = annotations["instructions"].index(text)
    spans = annotations["chunk_view"][i]
    parts = [words(" ".join(p)) for p in ast.literal_eval(annotations["new_instructions"])[i]]
    if len(spans) != len(parts) or any(not p for p in parts):
        return None
    tokens = list(re.finditer(r"[a-z0-9]+", text.lower()))
    flat = sum(parts, [])
    matcher = SequenceMatcher(None, flat, [t.group() for t in tokens], autojunk=False)
    align = {a + j: b + j for a, b, n in matcher.get_matching_blocks() for j in range(n)}
    choices = []
    for j, (a, b) in enumerate(spans):
        k = sum(map(len, parts[:j]))
        if not (1 < a < b <= len(anchors) and 0 < anchors[a-1] < anchors[-1]):
            continue
        if k not in align or not k or align.get(k-1) != align[k] - 1:
            continue
        ch = tokens[align[k]].start()
        start = next((t for t, (l, r) in enumerate(offsets) if l == ch), None)
        if start and start < len(offsets):
            choices.append((abs(anchors[a-1] - anchors[-1] / 2), a-1, b-1, start, parts[j]))
    return min(choices) if choices else None


def object_index(data, index):
    result = defaultdict(dict)
    for name, item in data["semantic"]["entities"].items():
        if name not in index:
            continue
        for text in [item["name"], item["category"], *item["aliases"]]:
            key = " ".join(words(text))
            if len(key) >= 3 and key not in {"wall", "floor", "ceiling", "object"}:
                result[key][index[name]] = item["position"]
    return result


def landmark(objects, phrase, path):
    """Proxy only: a named object near this segment and a distant namesake."""
    text = " " + " ".join(phrase) + " "
    options = []
    for key, items in objects.items():
        if " " + key + " " not in text or len(items) < 2:
            continue
        d = sorted((min(math.dist(x, p) for p in path), u) for u, x in items.items())
        if d[0][0] < 3 and d[1][0] - d[0][0] >= 0.5 and d[-1][0] > 3:
            options.append((-len(key), d[0][0], key, d[0][1], d[-1][1]))
    return min(options) if options else None


@contextmanager
def intervention(net, mode, ids):
    hook = None
    if mode in {"goal","goal_mid"}:
        def target(layer, args, predicted):
            cols = torch.as_tensor(ids, device=predicted.device)[:, None]
            if not args[0].gather(1, cols).isfinite().all():
                raise ValueError("Inaccessible intervention")
            return torch.zeros_like(predicted).scatter(1, cols, 1.0)
        hook = net.navigation.belief.register_forward_hook(target)
    elif mode in {"landmark", "namesake"}:
        def read_object(layer, args, output):
            # The last map attention reads one supplied map object, including
            # its pose. Preserve the value, spatial and output projections.
            q, nodes, chunks = args
            rows = torch.as_tensor(ids, device=q.device)
            geo = torch.cat([g for _, g in chunks], dim=1)
            spatial = layer.spatial(geo[torch.arange(len(q), device=q.device), rows])
            values = layer.values(layer.node_norm(nodes[rows])).view(len(q), layer.heads, -1)
            return layer.mix(torch.cat([values, spatial[:, None].expand(-1, layer.heads, -1)], -1).flatten(1))
        hook = net.reader.rounds[-1].full_map.register_forward_hook(read_object)
    elif mode == "reset":
        def reset(layer, args, output):
            x, memory, _ = args
            # Keep pose, visits, incoming edge and map fixed. Only remove GRU memory.
            events = layer.events(x["events"][x["episode"], x["step"]])
            local = memory.local[x["anchors"][x["episode"], x["step"]]]
            row = layer.fusion(torch.cat([events, local], -1))
            z, state = layer.gru(row[:, None].float())
            out = output[0].clone()
            out[x["episode"], x["step"]] = z[:, 0]
            return out, state
        hook = net.history.register_forward_hook(reset)
    try:
        yield
    finally:
        if hook is not None:
            hook.remove()


def states(g, starts, idx, ref, fg, raw, tokenizer, objects, stop):
    out = []
    for start in starts:
        i = start.eid
        item = ref[i]
        if item["reason"] or start.node is None:
            continue
        e = raw[i]
        text = e["instruction"]["instruction_text"]
        lab = fg[str(e["trajectory_id"])]
        if lab["scan"] != item["scene"] or text not in lab["instructions"]:
            raise ValueError("Annotation mismatch")
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens.offsets) != len(start.words):
            raise ValueError("Token offset mismatch")
        nodes = tuple(idx[k] for k in item["node_ids"])
        route, end, _ = teaching_plan(g, nodes)
        if start.node != route[0] or route[-1] not in stop[i]:
            raise ValueError("Invalid diagnostic endpoint")
        progress = [0]
        for u, v in zip(nodes, nodes[1:]):
            progress.append(progress[-1] + len(shortest_path(g, u, v)[0]))
        if progress[-1] != len(route)-1:
            raise ValueError("Reference expansion mismatch")
        anchors = [progress[j] for j in item["anchor_steps"]]
        part = clause(text, lab, anchors, tokens.offsets)
        mid = len(route) // 2
        obj = offset = None
        if part:
            _, a, b, offset, phrase = part
            mid = anchors[a]
            obj = landmark(objects, phrase, [g.xyz[u] for u in route[mid:anchors[b]+1]])
        if 0 < mid < len(route)-1:
            out.append(dict(start=start, eid=i, route=route, end=end, mid=mid,
                            offset=offset, obj=obj))
    return out


def prefix(g, case, middle):
    state, run = begin(g, case["start"])
    history = [state.event]
    if middle:
        for u in case["route"][1:case["mid"]+1]:
            history.append(state.advance(u))
    return state, run, history


def segment(case, state, history, mode):
    w = case["start"].words
    if mode == "progress":
        w = w[case["offset"]:]
    elif mode == "prefix":
        w = w[:-case["offset"]]
    row = pose(len(history)-1, state.start, state.initial_rotation, state.node,
               state.position.tolist(), state.rotation)
    return Segment(case["scene"], case["eid"], w, history, [row])


def probe(net, enc, g, cases, mode):
    m = enc.memory
    rows, ids = [], []
    for c in cases:
        st, _, history = prefix(g, c, True)
        rows.append(segment(c, st, history, mode))
        if mode in {"landmark", "namesake"}:
            ids.append(c["obj"][3 if mode == "landmark" else 4])
        else:
            ids.append(m.index.column[c["route"][-1]])
    with intervention(net, mode, ids):
        y = net(enc, inputs(rows, m))
    top = m.rows[y.points.argmax(1)].tolist()
    for c, point, halt in zip(cases, top, y.stop.tolist(), strict=True):
        j = c["mid"]
        legal = c["route"][j+1:c["end"][j]+1]
        c["results"][mode] = dict(legal=point in legal, go_legal=halt < 0 and point in legal,
                                  halt=halt >= 0, point=point)


def rollout(net, enc, g, cases, mode, stop):
    m = enc.memory
    pending = [prefix(g, c, mode == "handover") for c in cases]
    if mode == "handover":
        for c, (st, r, hist) in zip(cases, pending):
            r["nodes"] = [g.ids[u] for _, u in hist]
    active = list(range(len(cases)))
    while active:
        subset = [cases[i] for i in active]
        rows = [segment(cases[i], pending[i][0], pending[i][2], "full") for i in active]
        cols = [m.index.column[c["route"][-1]] for c in subset]
        x = inputs(rows, m)
        if mode == "goal" and not x["accessible"][torch.arange(len(cols)), cols].all():
            raise ValueError("Goal no longer reachable")
        with intervention(net, mode, cols):
            y = net(enc, x)
        points = m.rows[y.points.argmax(1)].tolist()
        keep = []
        for i, point, halt in zip(active, points, y.stop.tolist(), strict=True):
            c = cases[i]
            state, run, hist = pending[i]
            target = None if halt >= 0 or state.node == point else point
            events, _ = execute(g, m.index, state, run, target, 117)
            hist.extend(events)
            if run["status"] is None:
                keep.append(i)
            else:
                c["results"][mode] = dict(success=run["status"] == "STOP" and state.node in stop[c["eid"]],
                                            status=run["status"], edges=len(hist)-1)
        active = keep


def summarize(records):
    summary = {}
    for mode in ["baseline", "goal", "handover", "stop_at_arrival", "full", "goal_mid",
                 "reset", "progress", "prefix", "landmark", "namesake"]:
        paired = [r for r in records if mode in r]
        if not paired:
            continue
        key = "success" if "success" in paired[0][mode] else "go_legal"
        baseline = "baseline" if key == "success" else "full"
        values = [(r[baseline][key], r[mode][key]) for r in paired]
        summary[mode] = dict(n=len(values), outcome=key, before=sum(a for a,b in values),
                             after=sum(b for a,b in values), gained=sum(b and not a for a,b in values),
                             lost=sum(a and not b for a,b in values))
    return summary


@torch.inference_mode()
def main(root, annotations, out):
    from tokenizers import Tokenizer
    from c8_generalization import stage

    exit_if_paused(out)
    with stage(out, "preflight"):
        c = read(root / "data/config.json")
        assert c["navigation"]["success_m"] == 3 and c["policy"]["edge_budget"] == 117
        meta = read(annotations / "val_unseen.json")
        assert meta["split"] == "val_unseen"
        stop = {i: set(v) for i, (s, v) in meta["records"].items()}
        ref = read(root / "data/val_unseen-episodes.json")
        fg = {str(e["path_id"]): e for e in read(annotations / "FGR2R_val_unseen.json")}
        tok = Tokenizer.from_file(str(Path(c["data"]["text_root"]) / "tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()
        f = Path(c["data"]["episode_root"]) / "val_unseen/val_unseen.json.gz"
        with gzip.open(f) as stream:
            raw = {str(e["episode_id"]): e for e in json.load(stream)["episodes"]}
        tag = read(root / "summary.json")["best_r2r"]["tag"]
        with gzip.open(root / tag / "r2r/trajectories.jsonl.gz") as stream:
            logged = {r["episode"]:r for r in map(json.loads, stream)}
        if not (stop.keys() == ref.keys() == raw.keys() == logged.keys() and len(raw)==1839):
            raise ValueError("Validation split differs")
        net, maps, _ = initialize(c, read(root / "english.json"), "cuda")
        restore(root, tag, net, maps)
        roster = ValidationRollout(c, split="val_unseen")
        if set(roster.scenes) != maps.unseen or set(roster.scenes) & maps.allowed:
            raise ValueError("Training split in diagnostic")
        print("Validation-only interventions on", root, tag, flush=True)
    records = {}
    with stage(out, "diagnostics"), (out / "results.jsonl").open("w") as stream:
        for scene, starts in roster.scenes.items():
            g = maps.graphs[scene]
            idx = {k:i for i,k in enumerate(g.ids)}
            objects = object_index(read(Path(c["data"]["map_root"]) /
                                        "reference_only/val_unseen" / scene / "map.json"), idx)
            enc = net.encode(maps(maps.memories[scene]))
            cases = states(g, starts, idx, ref, fg, raw, tok, objects, stop)
            for start in starts:
                i = start.eid
                assert meta["records"][i][0] == scene
                old = logged[i]
                success = old["metrics"]["success"]
                assert (old["status"] == "STOP" and idx[old["nodes"][-1]] in stop[i]) == success
                arrives = any(idx[w["node"]] in stop[i] for w in old["decisions"])
                records[i] = dict(baseline=dict(success=success), stop_at_arrival=dict(success=arrives))
            for c0 in cases:
                i = c0["eid"]
                c0.update(scene=scene, results=records[i])
            for k in range(0, len(cases), 16):
                exit_if_paused(out)
                batch = cases[k:k+16]
                for mode in ("full", "reset", "goal_mid", "progress", "prefix", "landmark", "namesake"):
                    use = batch
                    if mode in ("progress", "prefix"):
                        use = [c0 for c0 in batch if c0["offset"]]
                    elif mode in ("landmark", "namesake"):
                        use = [c0 for c0 in batch if c0["obj"]]
                    if use:
                        probe(net, enc, g, use, mode)
                for mode in ("control", "goal", "handover"):
                    rollout(net, enc, g, batch, mode, stop)
            for start in starts:
                i = start.eid
                print(json.dumps(dict(id=i, scene=scene, **records[i])), file=stream)
            stream.flush()
            print(scene, len(cases), summarize(records.values()), flush=True)
            write(out / "partial.json", summarize(records.values()))
    with stage(out, "verify"):
        checked = [r for r in records.values() if "control" in r]
        same = sum(r["control"]["success"] == r["baseline"]["success"] for r in checked)
        summary = summarize(records.values())
        write(out / "summary.json", dict(diagnostic_only=True, matched_control=same,
                                        control_size=len(checked), results=summary))
        if len(records) != 1839 or not checked or same != len(checked):
            raise ValueError("Offline control differs from deployment. Inspect paired controls.")
        print("Verified", summary, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
