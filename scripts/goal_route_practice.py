"""Brief paired movement practice with a fixed reference on real train commands."""

from collections import defaultdict
from time import perf_counter
import random

import torch

from cognitive_vln.map_policy.rollout import Start
from goal_route_direction import read_directions
from keypoint_wait import exit_if_paused


def practice_schedule(rows, samples, seed, steps):
    """Four different poses and four real rehearsal instructions per scene batch."""
    rng = random.Random(seed)
    poses, real = defaultdict(list), defaultdict(list)
    for eid, (scene, _) in samples.items():
        real[scene].append(eid)
        pairs = [r for r in rows.get(eid, ()) if r.kind != "full"]
        if len(pairs) == 4:
            poses[scene].append(eid)
    plan = []
    scenes = sorted(sc for sc, ids in poses.items() if len(ids) >= 4)
    if not scenes:
        raise ValueError("No training scene supports four distinct paired poses")
    while len(plan) < steps:
        rng.shuffle(scenes)
        for sc in scenes:
            ids = rng.sample(poses[sc], 4)
            keep = rng.sample(real[sc], 4)
            plan.append(dict(scene=sc, ids=ids, keep=keep))
            if len(plan) == steps:
                break
    return plan


def reference_loss(current, anchor):
    """KL from the previous checkpoint at the same pose, over the exact same support."""
    total = 0.
    for x, t in zip(current, anchor, strict=True):
        x = x.float().log_softmax(-1)
        t = t.float().log_softmax(-1)
        legal = t.isfinite()
        delta = t.masked_fill(~legal, 0.) - x.masked_fill(~legal, 0.)
        total = total + (t.exp()*delta).sum(-1)
    return total.mean()


def observe(model, tokenizer, encoded, ids, samples, register):
    sc = encoded.memory.scene
    entries = [(i, samples[i][1]["text"]) for i in ids]
    register(model, tokenizer, sc, entries)
    starts = []
    for eid in ids:
        scene, row = samples[eid]
        if sc != scene:
            raise ValueError("Wrong scene in rehearsal")
        starts.append(Start(eid, row["route"][0], row["rotation"], model.bank.rows[sc, eid][0][0]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = model(encoded, starts)
        return state.destination.float(), model.count_logits(state).float()


def practice(model, tokenizer, opt, maps, samples, directions, policy,
             register, encode, seed, out, *, steps=240):
    """Reuse the actual optimizer and its moments. Restore normal rates before full training."""
    plan = practice_schedule(directions.rows, samples, seed, steps)
    was_training = model.training
    rates = [group["lr"] for group in opt.param_groups]
    model.eval()
    t0 = perf_counter()
    try:
        by_scene = defaultdict(list)
        for j, batch in enumerate(plan):
            by_scene[batch["scene"]].append(j)
        with torch.no_grad():
            references = [None]*steps
            for sc, indices in by_scene.items():
                exit_if_paused(out)
                encoded = encode(model, maps[sc])
                for j in indices:
                    references[j] = observe(model, tokenizer, encoded, plan[j]["keep"], samples, register)
                del encoded
        for group in opt.param_groups:
            if group["name"] in ("policy", "language"):
                group["lr"] *= 12
        summary = dict(steps=steps, scenes=len(by_scene), paired=16*steps, real=4*steps,
                       rates={g["name"]: g["lr"] for g in opt.param_groups}, schedule=plan)
        print("Practice references", len(by_scene), "scenes", round(perf_counter()-t0, 1), "s", flush=True)
        for j, b in enumerate(plan):
            exit_if_paused(out)
            memory = maps[b["scene"]]
            opt.zero_grad(set_to_none=True)
            rows = [r for i in b["ids"] for r in directions.rows[i] if r.kind != "full"]
            nearby = policy._nearby(memory, memory.xyz.device, model.radius)
            encoded = encode(model, memory)
            terms, _, scores, chosen, _, valid, _ = read_directions(
                model, tokenizer, encoded, rows, register, nearby, policy.draws)
            current = observe(model, tokenizer, encoded, b["keep"], samples, register)
            preserve = reference_loss(current, references[j])
            loss = .25*terms.mean() + .15*preserve
            check = j == 0 or (j+1) % 40 == 0 or j+1 == steps
            if check:
                scores.retain_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if check:
                if any(p.grad is not None for p in model.lower.parameters()):
                    raise ValueError("Frozen encoder changed during practice")
                g = scores.grad.masked_fill(~valid, 0.).sum(1)
                if not g.isfinite().all() or (g > 1.e-6).any():
                    raise ValueError("Invalid movement practice gradient")
                if j == 0 and abs(float(preserve.detach())) > 1.e-4:
                    raise ValueError("Rehearsal mismatch at initialization")
                b["audit"] = dict(norm=float(norm), kl=float(preserve.detach()),
                                  targets=[r.target for r in rows], gradient=g.tolist(),
                                  picked=chosen.tolist(), valid=valid.sum(1).tolist())
                print("practice", j+1, "of", steps, "kl", b["audit"]["kl"],
                      "seconds", round(perf_counter()-t0, 1), flush=True)
            opt.step()
            ok = valid.gather(1, chosen[:, None]).flatten()
            b.update(correct=int(ok.sum()), both=int(ok.reshape(-1, 2).all(1).sum()))
            del encoded, terms, scores, loss, preserve, current
        summary["seconds"] = perf_counter()-t0
        return summary
    finally:
        for group, lr in zip(opt.param_groups, rates, strict=True):
            group["lr"] = lr
        model.bank.rows.clear()
        model.train(was_training)
        model.lower.eval()
