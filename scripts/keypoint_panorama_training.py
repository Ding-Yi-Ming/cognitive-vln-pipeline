"""Additional route and five-way STOP supervision, preserving the original batches."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from cognitive_vln.map_policy.config import read, write
from keypoint_added_routes import divide
from keypoint_policy_pair import geometry
from keypoint_ranking import targets
from keypoint_verifier import train_evidence, verification_loss


# These bounds apply to gradients before the existing clipping and AdamW step.
# They do not guarantee preservation of individual navigation decisions.
MAX_RATIO = .25
WEIGHT = .20
TASKS_PER_STEP = 32
MICROBATCH = 16


def retention(before, after):
    """Track previously successful tasks, keeping the official selection separate."""
    if len(before) != 1839 or before.keys() != after.keys():
        raise ValueError("Incomplete R2R retention check")
    changes = Counter((old, after[k]) for k, old in before.items())
    return dict(kept=changes["success", "success"],
                lost_to_ranking=changes["success", "misrank"],
                lost_to_coverage=changes["success", "no_hit"],
                lost_to_attachment=changes["success", "unattached"],
                gained=sum(n for (a, b), n in changes.items() if a != "success" and b == "success"),
                transitions={f"{a}->{b}": n for (a, b), n in changes.items()})


def draw(rows, epoch, period, scene):
    """Rotate the wordings of a path across epochs, without replacement."""
    cycle, offset = divmod(epoch - 1, period)
    rng = random.Random(f"173/panorama/{scene}/{cycle}")
    routes = defaultdict(list)
    for r in rows:
        routes[r["node"], r["labels"][-1]].append(r)
    buckets = list(routes.values())
    rng.shuffle(buckets)
    selected = []
    i = 0
    for group in buckets:
        rng.shuffle(group)
        selected.extend(group[(offset-i) % period::period])
        i += len(group)
    return selected


def chunks(rows):
    """Do not fragment the five routes for an instruction across forwards."""
    n = math.ceil(len(rows) / MICROBATCH)
    for i in range(n):
        yield rows[i * len(rows) // n:(i+1) * len(rows) // n]


def mix_gradients(params, extra, weight, audit):
    """Bound the norm of the added signal separately for each optimizer group."""
    pairs = [(p.grad, g) for p, g in zip(params, extra, strict=True)
             if p.grad is not None and g is not None]
    if not pairs:
        return None
    main, new = zip(*pairs)
    a, b = (torch.stack(torch._foreach_norm(xs)).float().norm() for xs in (main, new))
    scale = (MAX_RATIO * a / b.clamp_min(1.e-20)).clamp_max(weight)
    proof = None
    if audit:
        dot = sum(torch.dot(x.flatten(), y.flatten()) for x, y in pairs)
        cosine = dot / (a*b).clamp_min(1.e-20)
        proof = dict(original=float(a), extra=float(b), scale=float(scale), cosine=float(cosine),
                     ratio=float(scale*b/a.clamp_min(1.e-20)))
        if not math.isfinite(proof["ratio"]) or proof["ratio"] > MAX_RATIO + 1.e-5:
            raise ValueError("Additional gradient exceeds the configured budget")
    torch._foreach_mul_(new, scale)
    torch._foreach_add_(main, new)
    return proof


def extra_loss(ctx, net, item, audit):
    """One shared map/text pass. Only the model proposes routes to the verifier."""
    _, scene, rows = item
    net.eval()
    encoded, starts, labels, frozen = ctx.expansion.live_inputs(ctx, net, item)
    geom = geometry(ctx, encoded.memory)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = net(encoded, starts, frozen=frozen)
        with torch.no_grad():
            groups = net.generate(state, starts, geom, None)
            if any(len(g) != 5 or not all(q.complete for q in g) for g in groups):
                raise ValueError("Incomplete on-policy choice set")
            features = net.critic.inputs(state, groups, geom[1], starts)
        # Convert training columns back to physical graph node IDs. The
        # accepted stop set is never passed to generate or critic.inputs.
        stops = {r["id"]: {int(state.index.rows[c]) for c in r["sites"]} for r in rows}
        truth, keep = targets(groups, starts, stops)
        sample = features, truth.cuda(), keep.cuda()
        examples = (sample, sample)
        supervision, walk = train_evidence(net.critic, state, SimpleNamespace(starts=starts),
                                            groups, stops, examples, {}, audit)
    # Exit the sampling autocast scope: its no-grad cached weights must
    # never be reused for backpropagation through the route decoder.
    net.train()
    net.lower.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Use the real five with and without the parent, as for the human tasks.
        score = verification_loss(net.critic, examples, supervision, detach=True)
        route, _, evidence = net.objective(state, *labels, audit=audit)
    mixed = int(((truth.bool() & keep).any(1) & (~truth.bool() & keep).any(1)).sum())
    proof = None
    if audit:
        if (evidence["here"] != [state.index.column[r["node"]] for r in rows]
                or not torch.isfinite(score + route)):
            raise ValueError("Incorrect new route supervision")
        proof = dict(scene=scene, ids=[s.eid for s in starts], truth=truth.tolist(), keep=keep.tolist(),
                     first=walk["first"], decision=evidence["decision"], mixed=mixed,
                     route=float(route.detach()), score=float(score.detach()), gradients={})
    return route + score, mixed, proof


class PanoramaTraining:
    """A separate schedule prevents new examples from replacing old ones."""

    def __init__(self, ctx):
        self.folder = Path(ctx.catalog) / "panorama"
        info = read(self.folder / "verified.json")
        audit = read(self.folder / "audit.json")
        if (info["parent"] != str(ctx.base) or info["catalog"] != str(ctx.catalog)
                or info["split"] != "train" or not set(info["scenes"]) <= ctx.maps.allowed
                or set(info["scenes"]) & ctx.maps.unseen or audit["errors"]
                or audit["checked"] != info["totals"]["kept"]
                or audit["scenes"] != len(info["scenes"])):
            raise ValueError("Expected independently verified training paths")
        self.scenes = info["scenes"]
        self.period = math.ceil(audit["checked"] / (TASKS_PER_STEP * len(ctx.data)))
        self.config = dict(source=info["source"], totals=info["totals"], period=self.period,
                           max_ratio=MAX_RATIO, weight=WEIGHT, candidates=5, microbatch=MICROBATCH)

    def start(self, ctx, epoch):
        groups = []
        for sc, counts in self.scenes.items():
            with (self.folder / (sc + ".jsonl")).open() as f:
                rows = list(map(json.loads, f))
            if len(rows) != counts.get("kept", 0) or any(
                    not row["id"].startswith(f"panorama/{sc}/") for row in rows):
                raise ValueError("Changed training source")
            selected = draw(rows, epoch-ctx.panorama_after, self.period, sc)
            if selected:
                groups.append(("panorama", sc, selected))
        self.items = divide(groups, len(ctx.data), epoch)
        ids = [[row["id"] for row in rows] for _, _, rows in self.items]
        self.n = sum(map(len, ids))
        if (len({x for batch in ids for x in batch}) != self.n or min(map(len, ids)) < 1
                or max(map(len, ids)) > 32):
            raise ValueError("Repeated or oversize new batch")
        self.average = self.n / len(self.items)
        self.totals = Counter()
        write(ctx.out / f"panorama-{epoch:02d}.json", dict(ids=ids, count=self.n, **self.config))
        print("Additional instructions", self.n, "candidates", 5*self.n,
              "maximum batch", max(map(len, ids)), "period", self.period, flush=True)

    def gradients(self, ctx, arm, step, seed, audit):
        if step != self.totals["batches"] + 1:
            raise ValueError("Out-of-order panorama supervision")
        item = self.items[step-1]
        rows = item[2]
        self.weight = WEIGHT * len(rows) / self.average
        # Restore the exact human batch seed before its original forward.
        torch.cuda.manual_seed(seed + 10000000)
        mixed, proofs = 0, []
        for chunk in chunks(rows):
            loss, count, proof = extra_loss(ctx, arm.module, (item[0], item[1], chunk), audit)
            (loss * (len(chunk) / len(rows))).backward()
            mixed += count
            if audit:
                proofs.append(proof)
        self.proof = None
        if audit:
            self.proof = dict(scene=item[1], mixed=mixed, gradients={}, first=proofs[0]["first"],
                              batches=[len(p["ids"]) for p in proofs],
                              decision=[p["decision"] for p in proofs])
            for key in ("ids", "truth", "keep"):
                self.proof[key] = [v for p in proofs for v in p[key]]
            for key in ("route", "score"):
                self.proof[key] = sum(p[key]*len(p["ids"]) for p in proofs) / len(rows)
        self.new = {k: [p.grad for p in params] for k, params in arm.parts.items()}
        arm.opt.zero_grad(set_to_none=True)
        self.totals.update(tasks=len(rows), points=sum(len(r["labels"]) for r in rows),
                           mixed=mixed, candidates=len(rows)*5, batches=1)

    def merge(self, arm, group):
        evidence = mix_gradients(arm.parts[group], self.new.pop(group), self.weight, self.proof is not None)
        if self.proof is not None:
            self.proof["gradients"][group] = evidence

    def finish(self):
        if self.totals["tasks"] != self.n or self.totals["batches"] != len(self.items) or self.new:
            raise ValueError("Missing panorama batches or gradient groups")
        self.items = []
        print("Additional supervision", self.totals, flush=True)
        return dict(self.totals)
