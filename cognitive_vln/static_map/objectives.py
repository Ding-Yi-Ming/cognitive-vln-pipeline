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


def region_contents(task, z, g):
    """Targets are known object categories linked by direct memberships."""
    rooms = (g['kind'] == KINDS.index('region')).nonzero().flatten()
    a, b = g['edge']
    selected = ((g['rel'] == RELATIONS.index('membership')) &
                (g['kind'][a] == KINDS.index('object')) & (g['label'][a] >= 0))
    if selected.any():
        logits = task.contents(z[rooms]).float()
        target = torch.zeros_like(logits)
        rows = torch.searchsorted(rooms, b[selected])
        target[rows, g['label'][a[selected]]] = 1
        # No labelled members means unknown contents, not an empty room.
        return logits, target
    empty = z.new_empty((0, task.contents.out_features))
    return empty, empty


def losses(task, z, p, g, mask, indices, weights, class_weights, clean, links=None):
    n = len(g['kind'])
    selection = torch.ones(n, dtype=torch.bool, device=z.device) if clean else mask['sem']
    fields = torch.ones_like(g['valid']) if clean else mask['fields']
    ce = F.cross_entropy(p['category'], g['label'], weight=class_weights,
                         ignore_index=-1, reduction='none')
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
        numeric=balanced(F.smooth_l1_loss(p['x'], g['x'].float(), reduction='none'),
                         fields & g['valid'], g['kind']),
        validity=balanced(F.binary_cross_entropy_with_logits(p['valid'], g['valid'].float(),
                                                             reduction='none'), fields, g['kind']),
        attributes=attributes,
        kind=balanced(F.cross_entropy(p['kind'], g['kind'], reduction='none'),
                      selection, g['kind']) if clean else z.sum() * 0,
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
        target = torch.zeros_like(logits); target[:, 0] = 1
        terms['link'] = (F.binary_cross_entropy_with_logits(logits[:, 0], target[:, 0]) +
                         F.binary_cross_entropy_with_logits(logits[:, 1:], target[:, 1:])) / 2
    # Decode recorded object classes using only the contextual region row.
    terms['contents'] = z.sum() * 0
    if clean:
        logits, target = region_contents(task, z, g)
        if target.numel():
            valid = target.any(dim=1, keepdim=True)
            positive = safe_mean(F.softplus(-logits), target.bool())
            negative = safe_mean(F.softplus(logits), valid & ~target.bool())
            terms['contents'] = (positive + negative) / 2
    total = sum(terms[key] * float(weights[key]) for key in terms)
    return total, terms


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
        for candidate in pool[torch.randint(len(pool), (max(32, negatives * 8),), generator=rng)].tolist():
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
    return dict(pairs=pair_tensor, relation=torch.tensor(relations, dtype=torch.long, device=device),
                width=negatives + 1, attempted=int(indices.numel()), groups=len(pairs) // (negatives + 1))
