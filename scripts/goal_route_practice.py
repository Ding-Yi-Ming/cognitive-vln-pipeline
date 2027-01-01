"""Compare a verified command prefix and its full instruction at the same pose."""

from collections import defaultdict
from time import perf_counter
import random

import numpy as np
import torch

from cognitive_vln.map_policy.rollout import Start
from goal_route_direction import action_loss, paired_preference, winning_action
from keypoint_grpo import point_logits
from keypoint_wait import exit_if_paused


def practice_schedule(segments, samples, seed, steps):
    """Six distinct parent commands and four extra real commands from the same scene."""
    rng = random.Random(seed)
    parents, real = {}, defaultdict(list)
    for eid, (scene, _) in samples.items():
        real[scene].append(eid)
    for sc, rows in segments.items():
        grouped = defaultdict(list)
        for key, row in rows.items():
            ref = row["ref_id"]
            if ref not in samples or samples[ref][0] != sc or row["scene"] != sc or key in samples:
                raise ValueError("Mismatched practice parent")
            grouped[ref].append(key)
        if len(grouped) >= 6 and len(real[sc]) >= 10:
            parents[sc] = grouped
    plan = []
    scenes = sorted(parents)
    if not scenes:
        raise ValueError("No training scene supports six distinct parent commands")
    while len(plan) < steps:
        rng.shuffle(scenes)
        for sc in scenes:
            refs = rng.sample(list(parents[sc]), 6)
            ids = [rng.choice(parents[sc][i]) for i in refs]
            keep = rng.sample([i for i in real[sc] if i not in refs], 4)
            plan.append(dict(scene=sc, ids=ids, refs=refs, keep=keep))
            if len(plan) == steps:
                break
    return plan


def practice_inputs(batch, segments, samples, index):
    """Adjacent rows differ only by the suffix. Labels never enter the policy inputs."""
    sc = batch["scene"]
    ids, prompts = [], {}
    targets = np.zeros((2*len(batch["ids"]), len(index.rows)), dtype=bool)
    for k, (key, ref) in enumerate(zip(batch["ids"], batch["refs"], strict=True)):
        part = segments[sc][key]
        scene, full = samples[ref]
        if (part["ref_id"] != ref or sc != scene or sc != part["scene"]
                or full["route"][0] != part["start"] or part["rotation"] != full["rotation"]
                or not full["text"].startswith(part["text"]) or full["text"] == part["text"]):
            raise ValueError("Invalid continuation")
        ids.extend((key, ref))
        prompts[key] = sc, dict(text=part["text"], rotation=part["rotation"], route=[part["start"]])
        prompts[ref] = samples[ref]
        for i, row in enumerate((part, full)):
            targets[2*k+i, [index.column[u] for u in row["stops"]]] = True
    if not targets.any(1).all() or (targets[::2] & targets[1::2]).any():
        raise ValueError("Ambiguous continuation targets")
    for eid in batch["keep"]:
        ids.append(eid)
        prompts[eid] = samples[eid]
    if len(ids) != len(prompts):
        raise ValueError("Repeated continuation or rehearsal command")
    return ids, prompts, targets


def continuation_loss(raw, valid, nearby, draws):
    """Compare probability at both sets of locations and supervise actual covered-mass choices."""
    final = torch.ones(len(raw), device=raw.device, dtype=torch.bool)
    scores = point_logits(raw, final, nearby)
    mass, _ = action_loss(scores, valid, draws)
    loss = winning_action(scores, valid) + paired_preference(raw, valid) + .25*mass
    return loss, scores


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


def full_commands(outputs, paired):
    """Keep full prompts, including their original horizon. Prefixes have no length labels."""
    return tuple(torch.cat((x[1:paired:2], x[paired:])) for x in outputs)


def practice(model, tokenizer, opt, maps, samples, segments, policy,
             register, encode, seed, out, *, steps=240):
    """Reuse the actual optimizer and its moments. Restore normal rates before full training."""
    plan = practice_schedule(segments, samples, seed, steps)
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
                    ids, prompts, targets = practice_inputs(plan[j], segments, samples, maps[sc].index)
                    result = observe(model, tokenizer, encoded, ids, prompts, register)
                    references[j] = full_commands(result, len(targets))
                del encoded
        for group in opt.param_groups:
            if group["name"] in ("policy", "language"):
                group["lr"] *= 8
        summary = dict(steps=steps, scenes=len(by_scene), paired=12*steps, real=4*steps,
                       protected=10*steps,
                       rates={g["name"]: g["lr"] for g in opt.param_groups}, schedule=plan)
        print("Practice references", len(by_scene), "scenes", round(perf_counter()-t0, 1), "s", flush=True)
        for j, b in enumerate(plan):
            exit_if_paused(out)
            memory = maps[b["scene"]]
            opt.zero_grad(set_to_none=True)
            ids, prompts, targets = practice_inputs(b, segments, samples, memory.index)
            nearby = policy._nearby(memory, memory.xyz.device, model.radius)
            encoded = encode(model, memory)
            result = observe(model, tokenizer, encoded, ids, prompts, register)
            current = full_commands(result, len(targets))
            raw = result[0][:len(targets)]
            valid = torch.from_numpy(targets).to(raw.device) & raw.isfinite()
            terms, scores = continuation_loss(raw, valid, nearby, policy.draws)
            chosen = scores.detach().argmax(1)
            preserve = reference_loss(current, references[j])
            loss = .25*terms.mean() + .30*preserve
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
                    raise ValueError("Invalid continuation gradient")
                if j == 0 and abs(float(preserve.detach())) > 1.e-4:
                    raise ValueError("Rehearsal mismatch at initialization")
                b["audit"] = dict(norm=float(norm), kl=float(preserve.detach()),
                                  columns=raw.size(1), gradient=g.tolist(),
                                  picked=chosen.tolist(), valid=valid.sum(1).tolist())
                print("practice", j+1, "of", steps, "kl", b["audit"]["kl"],
                      "seconds", round(perf_counter()-t0, 1), flush=True)
            opt.step()
            ok = valid.gather(1, chosen[:, None]).flatten()
            b.update(short=int(ok[::2].sum()), full=int(ok[1::2].sum()),
                     both=int(ok.reshape(-1, 2).all(1).sum()))
            del encoded, terms, scores, loss, preserve, current, result, raw
        summary["seconds"] = perf_counter()-t0
        return summary
    finally:
        for group, lr in zip(opt.param_groups, rates, strict=True):
            group["lr"] = lr
        model.bank.rows.clear()
        model.train(was_training)
        model.lower.eval()
