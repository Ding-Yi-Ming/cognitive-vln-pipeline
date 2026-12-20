"""Per-kind/per-field reconstruction, plus explicit recorded-topology discrimination."""

import torch
from torch.nn import functional as F

from .data import KINDS, RELATIONS


def balanced(values, valid, kinds):
    """Each present kind and field is equally represented; empty terms stay differentiable."""
    if values.ndim == 1:
        values, valid = values[:, None], valid[:, None]
    # Avoid synchronizing the GPU once per field and kind to test for empty groups.
    selected = torch.stack([valid & (kinds == i)[:, None] for i in range(len(KINDS))])
    counts = selected.sum(dim=1)
    means = (values * selected).sum(dim=1) / counts.clamp_min(1)
    present = counts > 0
    per_kind = means.sum(1) / present.sum(1).clamp_min(1)
    return safe_mean(per_kind, present.any(1))


def safe_mean(values, valid):
    return (values * valid).sum() / valid.sum().clamp_min(1)


def losses(task, memory, p, g, mask, indices, weights, class_weights, clean, links, targets, pair_ids):
    z = memory.node_embeddings
    n = len(g['kind'])
    selection = torch.ones(n, dtype=torch.bool, device=z.device) if clean else mask['sem']
    fields = torch.ones_like(g['valid']) if clean else mask['fields']
    ce = F.cross_entropy(
        p['category'], g['label'], weight=class_weights, ignore_index=-1, reduction='none'
    )
    cosine = 1 - (p['semantic'] * F.normalize(g['text'].float(), dim=1)).sum(1)
    attributes = z.sum() * 0
    # Attributes are not independently masked. Clean-view reconstruction only.
    if clean:
        target = g['categorical']
        attr_ce = F.cross_entropy(torch.stack(p['categorical'], dim=2), target, reduction='none')
        attributes = balanced(attr_ce, target >= 2, g['kind'])
    terms = dict(
        category=balanced(ce, selection & (g['label'] >= 0), g['kind']),
        semantic=balanced(cosine, selection, g['kind']),
        numeric=balanced(
            F.smooth_l1_loss(p['x'], g['x'].float(), reduction='none'), fields & g['valid'], g['kind']
        ),
        validity=balanced(
            F.binary_cross_entropy_with_logits(p['valid'], g['valid'].float(), reduction='none'),
            fields,
            g['kind'],
        ),
        attributes=attributes,
        kind=balanced(F.cross_entropy(p['kind'], g['kind'], reduction='none'), selection, g['kind'])
        if clean
        else z.sum() * 0,
    )
    if indices.numel():
        terms['edge_type'] = F.cross_entropy(p['rel'], g['rel'][indices])
        error = F.smooth_l1_loss(p['relative'], g['e'][indices, :4].float(), reduction='none')
        terms['relative'] = safe_mean(error, g['ev'][indices, :4])
    else:
        terms['edge_type'] = z.sum() * 0
        terms['relative'] = z.sum() * 0
    terms['link'] = z.sum() * 0
    if links is not None and links['pairs'].shape[1]:
        logits = task.link_score(z, links['pairs'], links['relation']).reshape(-1, links['width'])
        target = torch.zeros_like(logits)
        target[:, 0] = 1
        terms['link'] = (
            F.binary_cross_entropy_with_logits(logits[:, 0], target[:, 0])
            + F.binary_cross_entropy_with_logits(logits[:, 1:], target[:, 1:])
        ) / 2
    counts = dict(
        category=(selection & (g['label'] >= 0)).sum(),
        semantic=selection.sum(),
        numeric=(fields & g['valid']).sum(),
        validity=fields.sum(),
        attributes=(g['categorical'] >= 2).sum() if clean else 0,
        kind=n if clean else 0,
        edge_type=len(indices),
        relative=g['ev'][indices, :4].sum(),
        link=links['groups'],
    )
    if clean:
        extra, valid = hierarchy_losses(task, memory, targets, pair_ids)
        terms.update(extra)
        counts.update(valid)
    return sum(value * weights[key] for key, value in terms.items()), terms, counts


def binary_balanced(values, valid, positive):
    masks = torch.stack((valid & positive, valid & ~positive))
    counts = masks.flatten(1).sum(1)
    means = (masks * values).flatten(1).sum(1) / counts.clamp_min(1)
    return safe_mean(means, counts > 0)


def approach_scores(task, z, data):
    rel = data['group'].new_full(data['group'].shape, RELATIONS.index('object_approach'))
    return task.link_score(z, data['pairs'], rel)


def multi_positive(scores, group, positive, n):
    def logsumexp(x):
        top = x.new_full((n,), -torch.inf).scatter_reduce_(0, group, x, 'amax').detach()
        return top + x.new_zeros(n).index_add_(0, group, (x - top[group]).exp()).log()

    if not n:
        return scores.sum() * 0
    return (logsumexp(scores) - logsumexp(scores.masked_fill(~positive, -torch.inf))).mean()


def hierarchy_losses(task, memory, targets, ids):
    pairs = targets['region_pairs']
    pred = task.hierarchical(memory, pairs['pairs'][:, ids])
    terms, counts = {}, {}
    for level in ('region', 'global'):
        if level not in pred:
            continue
        truth = targets['global_' if level == 'global' else level]
        presence, count = pred[level]
        positive = truth['presence']
        for key, value, valid in [
            (
                'presence',
                F.binary_cross_entropy_with_logits(presence, positive.float(), reduction='none'),
                truth['presence_valid'],
            ),
            (
                'count',
                F.smooth_l1_loss(count, truth['counts'].log1p(), reduction='none'),
                truth['count_valid'],
            ),
        ]:
            name = f'{level}_{key}'
            terms[name] = binary_balanced(value, valid, positive)
            counts[name] = valid.sum()
    if 'global_stats' in pred:
        t = targets['global_']
        error = F.smooth_l1_loss(pred['global_stats'], t['stats'].log1p(), reduction='none')
        terms['global_stats'] = safe_mean(error, t['stats_valid'])
        counts['global_stats'] = t['stats_valid'].sum()
    key = 'region_pair_region_only'
    terms[key] = F.cross_entropy(pred[key], pairs['bucket'][ids]) if len(ids) else pred[key].sum() * 0
    counts[key] = len(ids)
    data = targets['instance_pairs']
    scores = approach_scores(task, memory.node_embeddings, data)
    counts['object_approach'] = len(data['hard'])
    terms['object_approach'] = multi_positive(scores, data['group'], data['positive'], len(data['hard']))
    return terms, counts


def sample_edges(g, eligible, maximum, seed):
    ids = eligible.nonzero().flatten().cpu()
    rng = torch.Generator().manual_seed(int(seed))
    if len(ids) > maximum:
        ids = ids[torch.randperm(len(ids), generator=rng)[:maximum]]
    return ids.to(g['rel'].device)


def sample_links(g, indices, negatives, seed):
    """Contrast edges against same-target-type candidates NOT listed in this map.

    Closed-world serialized adjacency only; absence is not physical impossibility.
    Distinct negatives, exclude all true edges of the queried directed relation.
    Candidate sets with insufficient negatives are skipped and coverage is reported.
    """
    device = g['kind'].device
    edge, rel, kinds = g['edge'].cpu(), g['rel'].cpu(), g['kind'].cpu()
    rng = torch.Generator().manual_seed(int(seed))
    existing = {}
    for (a, b), r in zip(edge.T.tolist(), rel.tolist()):
        existing.setdefault((a, r), set()).add(b)
    pools = {k: (kinds == k).nonzero().flatten() for k in range(len(KINDS))}
    pairs, relations = [], []
    selected = indices.cpu()
    queries = zip(edge[:, selected].T.tolist(), rel[selected].tolist(), kinds[edge[1, selected]].tolist())
    for (a, b), r, kind in queries:
        pool = pools[kind]
        blocked = existing[(a, r)] | {a}
        chosen = []
        # Small bounded draws; fall back to exact filtering only when needed.
        for candidate in pool[
            torch.randint(len(pool), (max(32, negatives * 8),), generator=rng)
        ].tolist():
            if candidate not in blocked and candidate not in chosen:
                chosen.append(candidate)
                if len(chosen) == negatives:
                    break
        if len(chosen) < negatives:
            allowed = [x for x in pool.tolist() if x not in blocked]
            if len(allowed) < negatives:
                continue
            order = torch.randperm(len(allowed), generator=rng)[:negatives].tolist()
            chosen = [allowed[x] for x in order]
        pairs.extend((a, target) for target in [b] + chosen)
        relations.extend([r] * (negatives + 1))
    pair_tensor = torch.tensor(pairs, dtype=torch.long, device=device).reshape(-1, 2).T.contiguous()
    return dict(
        pairs=pair_tensor,
        relation=torch.tensor(relations, dtype=torch.long, device=device),
        width=negatives + 1,
        attempted=int(indices.numel()),
        groups=len(pairs) // (negatives + 1),
    )
