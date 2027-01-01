"""Training and weight migration for the full Qwen decision policy."""

import math

import torch
from torch.nn.utils.rnn import pad_sequence

from goal_route_decision import teacher_points, transfer_key


_FULL_RATES = dict(policy=1.e-5, language=2.e-6, projection=1.e-4)


def full_optimizer(model):
    groups = {k: [] for k in _FULL_RATES}
    for k, p in model.named_parameters():
        if not p.requires_grad:
            raise ValueError(f"Frozen parameter: {k}")
        name = ("language" if k.startswith("qwen.") else "projection"
                if k.startswith(("action", "readout.", "project.")) else "policy")
        groups[name].append(p)
    return torch.optim.AdamW([dict(name=k, lr=_FULL_RATES[k], params=v) for k, v in groups.items()],
                             weight_decay=.01, fused=True)


def set_full_lr(opt, scale):
    """Use absolute multiples of the original rates so restarts never compound a decay."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive, finite learning rate scale")
    if [g["name"] for g in opt.param_groups] != list(_FULL_RATES):
        raise ValueError("Unexpected full Qwen optimizer groups")
    for group in opt.param_groups:
        group["lr"] = scale * _FULL_RATES[group["name"]]


def restore_full(model, opt, saved):
    if saved.get("full_qwen"):
        opt.load_state_dict(saved["optimizer"])
        return
    # The common checkpoint uses parameter order within each optimizer group.
    # Reject any unsaved parameter or changed shape before reusing a moment.
    source = saved["optimizer"]
    old = {}
    for name in saved["weights"]:
        group = ("language" if name.startswith("tail.") else "projection"
                 if name.startswith("reader.language.adapter.") else "reestimate"
                 if name.startswith("revise.") else "policy")
        old.setdefault(group, []).append(name)
    if old.keys() != {g["name"] for g in source["param_groups"]}:
        raise ValueError("Unexpected common checkpoint optimizer")
    previous = {}
    for group in source["param_groups"]:
        for key, number in zip(old[group["name"]], group["params"], strict=True):
            if transfer_key(key) and number in source["state"]:
                previous[transfer_key(key)] = source["state"][number]
    current = opt.state_dict()
    names = {id(p): k for k, p in model.named_parameters()}
    for group, saved_group in zip(opt.param_groups, current["param_groups"], strict=True):
        for p, number in zip(group["params"], saved_group["params"], strict=True):
            key = names[id(p)]
            if key in previous:
                item = previous.pop(key)
                if any(item[k].shape != p.shape for k in ("exp_avg", "exp_avg_sq")):
                    raise ValueError(f"Bad optimizer transfer for {key}")
                current["state"][number] = item
    if previous:
        raise ValueError("Missing parameters in decision optimizer")
    opt.load_state_dict(current)


def update_probe(p, rows=None):
    """Check for a representable update at a position receiving a gradient."""
    def values(x):
        return x if rows is None else x.index_select(0, rows)

    before = values(p.detach()).clone()
    grad = values(p.grad).abs()

    def measure():
        # The largest gradient need not produce the largest AdamW step. That
        # single element can even round back to the same FP32 value.
        diff = (values(p.detach()) - before).abs()
        return float(diff.masked_fill(grad == 0, 0).amax()), float(grad.amax())

    return measure


def audit_parameters(model, ids):
    """Audit each probe tensor, limiting embeddings to this batch's vocabulary."""
    q = model.qwen
    probes = {f"layers.{i}": b.mlp.down_proj.weight for i, b in enumerate(q.layers)}
    probes["norm"] = q.norm.weight
    probes["embed_tokens"] = q.embed_tokens.weight
    other = dict(map=model.map_encoder.geometry.weight, reader=model.spatial[0].weight,
                 pose=model.pose[0].weight, route=model.navigation.query[-1].weight,
                 goal=model.condition.weight, length=model.navigation.count.weight,
                 projection=model.readout[1].weight, input=model.project[1].weight,
                 action=model.action)
    samples = {}
    for name, p in {**probes, **other}.items():
        if p.grad is None:
            raise ValueError(f"Missing gradient for {name}")
        samples[name] = update_probe(p, ids.unique() if name == "embed_tokens" else None)

    def check():
        lang, delta = {}, {}
        for name, measure in samples.items():
            change, grad = measure()
            if not (0 < change < math.inf and 0 < float(grad) < math.inf):
                raise ValueError(f"Invalid update for {name}: {change}, {grad}")
            if name in probes:
                lang[name] = dict(delta=change, gradient=float(grad))
            else:
                delta[name] = change
        delta["language"] = max(v["delta"] for v in lang.values())
        return lang, delta
    return check


def full_update(model, tokenizer, opt, memory, samples, ids, *, audit, batch_inputs, encode):
    opt.zero_grad(set_to_none=True)
    starts, labels = batch_inputs(model, tokenizer, memory, samples, ids)
    history = pad_sequence([torch.tensor(samples[i][1]["goal_prefix"], dtype=torch.long)
                            for i in ids], batch_first=True, padding_value=-1).to(memory.xyz.device)
    encoded = encode(model, memory)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = model(encoded, starts, history=teacher_points(labels[0]))
        loss, terms, proof = model.objective(state, *labels, audit=audit, goal_prefix=history)
    loss.backward()
    model.bank.rows.clear()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if audit:
        check = audit_parameters(model, state.words)
    opt.step()
    if not audit:
        return terms, {}
    language, delta = check()
    return terms, dict(scene=memory.scene, batches=[dict(ids=ids, **proof)], delta=delta,
                       language=language, norm=float(norm), map_tokens=len(memory.xyz),
                       text_tokens=state.valid[:, 1:].sum(1).tolist())
