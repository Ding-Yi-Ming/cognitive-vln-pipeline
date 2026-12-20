"""Train-only statistical controls and independent probes without graph messages."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import STRICT
from .data import KINDS
from .evaluation import classify, content_metrics
from .objectives import binary_balanced
from .targets import balanced_pairs


def fit_statistics(dataset):
    t = [v['global_'] for v in dataset.targets.values()]
    counts = torch.cat([v['counts'] for v in t])
    valid = torch.cat([v['count_valid'] for v in t])
    sizes = torch.tensor([v['coverage']['objects'] for v in dataset.targets.values()])[:, None]
    stats = torch.cat([v['stats'] for v in t])

    def mean(x):
        return (x * valid).sum(0, keepdim=True) / valid.sum(0, keepdim=True).clamp_min(1)

    return dict(
        class_rate=mean(counts > 0).tolist(),
        constant=mean(counts).tolist(),
        scale=((counts * valid).sum(0) / (sizes * valid).sum(0).clamp_min(1))[None].tolist(),
        regions=float(stats.mean()),
    )


def features(dataset, scene, strict):
    g = dataset.graphs[scene]
    t = dataset.targets[scene]
    r = (g['kind'] == KINDS.index('region')).nonzero().flatten()
    text = g['strict_text' if strict else 'text']
    obj = (g['kind'] == KINDS.index('object')) & (g['eval_label'] >= 0)
    pair = t['region_pairs']
    a, b = r[pair['pairs']]
    ok = (g['valid'][a, :3] & g['valid'][b, :3]).all(1)
    delta = (g['coordinates'][a[ok]] - g['coordinates'][b[ok]]).abs()
    geometry = torch.cat([delta, delta.norm(dim=1, keepdim=True)], 1).log1p()
    x = torch.cat([text[obj], g['x'][obj], g['valid'][obj].float()], 1)
    return x, g['eval_label'][obj], text[r], t['region'], geometry, pair['bucket'][ok]


def controls(training, dataset, cfg, seed):
    """CPU, predeclared epochs, clean object MLP, region text head and geometry pair MLP."""
    t = cfg['training']
    strict = t['mask_protocol'] == STRICT
    torch.manual_seed(seed)
    d = training.meta['dimension']
    n = len(training.schema['labels'])

    def mlp(dim, classes):
        return nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, classes))

    node = mlp(d + 2 * len(training.schema['fields']), n)
    geo = mlp(4, 5)
    region = nn.Linear(d, 2 * len(training.schema['object_labels']))
    opt = torch.optim.AdamW(
        nn.ModuleList([node, geo, region]).parameters(),
        lr=t['learning_rate'],
        weight_decay=t['weight_decay'],
    )
    data = [features(training, s, strict) for s in training.scenes]
    weights = training.class_weights()
    for epoch in range(t['epochs']):
        for i, (x, y, text, truth, dist, bucket) in enumerate(data):
            opt.zero_grad(set_to_none=True)
            logits, log_count = region(text).chunk(2, 1)
            pos = truth['presence']
            bce = F.binary_cross_entropy_with_logits(logits, pos.float(), reduction='none')
            err = F.smooth_l1_loss(F.softplus(log_count), truth['counts'].log1p(), reduction='none')
            loss = binary_balanced(bce, truth['presence_valid'], pos)
            loss = loss + 0.25 * binary_balanced(err, truth['count_valid'], pos)
            if len(y):
                loss = loss + F.cross_entropy(node(x), y, weight=weights)
            if len(bucket):
                ids = balanced_pairs(bucket, t['region_pair_budget'], seed + epoch * len(data) + i)
                loss = loss + F.cross_entropy(geo(dist[ids]), bucket[ids])
            loss.backward()
            opt.step()
    with torch.inference_mode():
        rows = [features(dataset, s, strict) for s in dataset.scenes]
        x, y, text, truth, dist, bucket = zip(*rows)
        logits, count = region(torch.cat(text)).chunk(2, 1)
        return dict(
            object_mlp=classify(torch.cat(y), node(torch.cat(x)).argmax(1), len(dataset.eval_classes)),
            geometry_pair=classify(torch.cat(bucket), geo(torch.cat(dist)).argmax(1), 5),
            region_text=content_metrics(
                logits,
                F.softplus(count),
                *(
                    torch.cat([v[key] for v in truth])
                    for key in ('counts', 'presence_valid', 'count_valid')
                ),
            ),
        )
