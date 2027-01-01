"""Verified extra problems for departure GRPO, kept out of evaluation."""

import json
from collections import Counter, defaultdict
from math import isfinite

import torch
from torch.nn.utils.rnn import pad_sequence

from cognitive_vln.map_policy.config import write
from cognitive_vln.map_policy.rollout import Start
from goal_route_grpo import DepartureGRPO
from goal_route_scale import SCALE_WEIGHT, schedule


def object_goals(path, maps, samples):
    """Only accept explicit training instances with distinguishable approach sites.

    The R2R demonstration verifies the pose and reachability. The REVERIE noun
    identifies the instance. Neither the demonstration nor the action verb is
    an action label for this task.
    """
    scenes, links = defaultdict(dict), {}
    keys, seen = set(), set()
    with path.open() as stream:
        for row in map(json.loads, stream):
            if row["source"] != "reverie" or row["source_release"] != "train_v2":
                raise ValueError("Expected official REVERIE training commands")
            if not row["stronger_cue"] or row["point_room_category"] == "room":
                continue
            sc, key, ref = row["scene"], row["id"], row["ref_id"]
            if sc not in maps or ref not in samples or samples[ref][0] != sc:
                raise ValueError("Object command lacks a matched training demonstration")
            demo = samples[ref][1]
            m = maps[sc]
            if sc not in links:
                links[sc] = defaultdict(set)
                edges = m.links[:, m.link_features[:, -1].bool()]
                for obj, point in edges.T.tolist():
                    links[sc][obj].add(point)
            obj = row["object_row"]
            start = row["start"]
            stops = set(row["stops"])
            verified = {p["row"] for p in row["points"] if p["quality"] == "near"
                        and p["same_official_room"] and p["reachable"] and not p["shared"]}
            identity = (sc, start, tuple(row["rotation"]), " ".join(row["text"].lower().split()))
            if (key in keys or identity in seen or not identity[-1] or not row["strict"]
                    or not row["explicit_name"] or row["visual_cues"] or row["action_supervision"]
                    or row["supervision"] != "object_location_only" or not row["disjoint_outside_demo"]
                    or demo["source"] != "r2r" or demo["trajectory"] != str(row["path_id"])
                    or start != demo["route"][0] or demo["rotation"] != row["rotation"]
                    or not 0 <= obj < len(m.ids) or m.ids[obj] != row["entity"]
                    or not m.valid[obj] or row["target"] not in stops or start in stops
                    or len(stops) != len(row["stops"]) or not stops <= set(demo["stops"])
                    or not stops <= verified or not stops <= links[sc][obj] or not row["rivals"]
                    or any(stops & links[sc][r["object_row"]] for r in row["rivals"])):
                raise ValueError(f"Ambiguous instance or mismatched pose in {sc}/{key}")
            cost = m.index.tree(start)[0]
            if not all(u in m.index.column and isfinite(cost[m.index.column[u]]) for u in stops):
                raise ValueError("Unreachable object supervision")
            seen.add(identity)
            keys.add(key)
            scenes[sc][key] = row
    if not keys:
        raise ValueError("No verified object commands")
    return dict(scenes)


def ordered_goals(scenes):
    """Leave endpoint-only synthetic commands in the localization phase."""
    result = {}
    for sc, rows in scenes.items():
        selected = {i: r for i, r in rows.items() if r["tier"] == "ordered"}
        if selected:
            result[sc] = selected
    if not result:
        raise ValueError("No ordered ScaleVLN commands")
    return result


class ExtraTasks:
    """One pass over each source alongside, never in place of, the human batches."""

    def __init__(self, sources, steps, human_count, device, seed, out):
        self.sources = sources
        self.plans, self.policies, self.expected = {}, {}, {}
        self.audit = set()
        self.pending = Counter()
        for offset, (name, (scenes, memories)) in enumerate(sorted(sources.items()), 1):
            if name not in ("scale", "reverie"):
                raise ValueError("Unexpected source")
            sizes = {sc: max(1, min(48, 65536 // len(memories[sc].xyz))) for sc in scenes}
            stream = seed + offset * 100003
            plan = schedule(scenes, sizes, steps, stream)
            self.plans[name] = plan
            self.policies[name] = DepartureGRPO(device, stream)
            # Avoid giving a small object batch the weight of an entire step.
            count = sum(map(len, scenes.values()))
            self.expected[name] = max(human_count, count) / steps
            audited = set()
            for k, parts in enumerate(plan, 1):
                for sc, ids in parts:
                    self.pending[name, sc] += 1
                    source = scenes[sc][ids[0]]["source"]
                    if source not in audited:
                        self.audit.add(k)
                        audited.add(source)
            print("New GRPO tasks", name, count, "commands", len(scenes), "buildings",
                  sum(map(len, plan)), "microbatches", flush=True)
        write(out, self.plans)

    def backward(self, model, tokenizer, step, register, encode, audit):
        evidence = []
        for name, (scenes, memories) in self.sources.items():
            direct = name == "reverie"
            policy = self.policies[name]
            for sc, ids in self.plans[name][step-1]:
                memory = memories[sc]
                rows = [scenes[sc][i] for i in ids]
                entries = [(f"{name}/{i}", r["text"]) for i, r in zip(ids, rows, strict=True)]
                register(model, tokenizer, sc, entries)
                starts = [Start(key, row["start"] if direct else row["route"][0],
                                row["rotation"], model.bank.rows[sc, key][0][0])
                          for (key, _), row in zip(entries, rows, strict=True)]
                col = memory.index.column
                sites = pad_sequence([torch.tensor([col[u] for u in r["stops"]]) for r in rows],
                                     batch_first=True, padding_value=-1).to(memory.xyz.device)
                weight = SCALE_WEIGHT * len(ids) / self.expected[name]
                proof = policy.backward(model, memory, starts, sites, weight, encode, audit=audit,
                                        endpoint_only=direct)
                model.bank.rows.clear()
                if audit:
                    if proof["here"] != [col[s.node] for s in starts]:
                        raise ValueError("Sampled at a different start")
                    evidence.append(dict(source=name, scene=sc, ids=ids, weight=weight,
                                         text=rows[0]["text"], **proof))
                self.pending[name, sc] -= 1
                if name == "scale" and self.pending[name, sc] == 0:
                    # Release the quadratic route tables after the last branch.
                    index = memory.index
                    for attr in ("_route_observations", "_metric_edges"):
                        index.__dict__.pop(attr, None)
                    policy.coverage.pop((index, model.radius), None)
        return evidence

    def stats(self, *, final=False):
        stats = {}
        for name, policy in self.policies.items():
            result = policy.stats()
            if final:
                expected = sum(map(len, self.sources[name][0].values()))
                if (result["groups"] != expected or sum(result[k] for k in
                        ("mixed", "all_hit", "recover", "unreachable")) != expected
                        or result["endpoint_only"] != (expected if name == "reverie" else 0)
                        or any(self.pending.values()) or result["unreachable"]):
                    raise ValueError("Incomplete or unreachable extra policy groups")
            stats[name] = dict(**result, extra_weight=SCALE_WEIGHT, normalizer=self.expected[name])
        return stats
