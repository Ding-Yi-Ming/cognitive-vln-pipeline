"""All metrics are computed from final memory. Aggregate sufficient statistics by building."""

import json
from collections import defaultdict
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from .data import FIELDS, KINDS, RELATIONS
from .objectives import approach_scores
from .scoring import ranking, similarity, strict_matmul
from .targets import to_device
from .views import visible


def precision(device, mode):
    if device.type == 'cuda' and mode == 'bf16':
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 unsupported')
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


def ratio(a, b):
    return float(a / b) if b else None


def avg(x):
    return float(x.float().mean()) if x.numel() else None


def classify(y, pred, n):
    conf = torch.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    count, predicted, tp = conf.sum(1), conf.sum(0), conf.diag()
    f1 = 2 * tp / (count + predicted).clamp_min(1)
    recall = tp / count.clamp_min(1)
    return dict(
        n=len(y),
        accuracy=avg(y == pred),
        macro_f1=avg(f1[count > 0]),
        balanced_accuracy=avg(recall[count > 0]),
        all_macro_f1=avg(f1),
        per_class={
            str(i): dict(n=int(count[i]), f1=float(f1[i]), recall=ratio(tp[i], count[i]))
            for i in range(n)
        },
    )


def content_metrics(logits, log_counts, counts, present, valid, detailed=True):
    truth = counts > 0
    pred = logits > 0
    tp = (truth & pred & present).sum(0)
    support, guessed = (truth & present).sum(0), (pred & present).sum(0)
    f1 = 2 * tp / (support + guessed).clamp_min(1)
    errors = (log_counts.expm1() - counts).abs()
    result = dict(
        n=int(present.any(1).sum()),
        valid_classes=int(present.sum()),
        micro_f1=ratio(2 * tp.sum(), (support + guessed).sum()),
        macro_f1=avg(f1[support > 0]),
        all_macro_f1=avg(f1) if present.any() else None,
        count_n=int(valid.sum()),
        nonzero_n=int((valid & truth).sum()),
        count_mae=avg(errors[valid]),
        nonzero_mae=avg(errors[valid & truth]),
        relative_error=ratio(errors[valid].sum(), counts[valid].sum()),
        log_mae=avg((log_counts - counts.log1p()).abs()[valid]),
    )
    if detailed:
        result['per_class'] = {
            str(i): dict(n=int(support[i]), f1=float(f1[i]), count_mae=avg(errors[:, i][valid[:, i]]))
            for i in range(len(f1))
        }
    return result


def geometry(error):
    distance = error.norm(dim=1)
    horizontal = error[:, [0, 2]].norm(dim=1)
    result = dict(n=len(error), euclidean_3d_m=avg(distance), horizontal_m=avg(horizontal))
    for label, x in [('horizontal', horizontal), ('3d', distance)]:
        for p in (90, 95):
            result[f'{label}_p{p}_m'] = float(torch.quantile(x, p / 100)) if len(x) else None
    return result


def retrieval(row, groups=None):
    n = len(row['strict_top1'])
    result = dict(n=n, **{k: avg(v) for k, v in row.items()})
    for label, index in (groups or {}).items():
        result[label] = {}
        for i in index.unique().tolist():
            select = index == i
            result[label][str(i)] = dict(
                n=int(select.sum()), **{k: avg(v[select]) for k, v in row.items()}
            )
    return result


class Metrics:
    def __init__(self):
        self.data = defaultdict(list)
        self.attempts = defaultdict(int)

    def add(self, key, *values):
        self.data[key].append(tuple(v.detach().cpu() for v in values))

    def combine(self, other):
        for k, v in other.data.items():
            self.data[k].extend(v)
        for k, v in other.attempts.items():
            self.attempts[k] += v

    def read(self, key):
        return tuple(torch.cat(col) for col in zip(*self.data[key]))

    def ranks(self, key, scores, positive, attempted, group=None, groups=()):
        self.attempts[key] += attempted
        if not scores.numel():
            return {}
        result = ranking(scores, positive, group)
        self.add('rank/' + key, *result.values(), *groups)
        return result

    def result(self, dataset, detailed):
        schema, labels = dataset.schema, dataset.eval_classes
        y, pred, k = self.read('category')
        objects = k == KINDS.index('object')
        obj = classify(y[objects], pred[objects], len(labels))
        freq = torch.tensor([schema['object_frequency'].get(c, 0) for c in labels])
        known = freq[y] > 0
        obj['coverage'] = avg(known[objects])
        for label, flag in [
            ('in_vocab', known),
            ('oov', ~known),
            ('tail', known & (freq[y] < 20)),
            ('common', freq[y] >= 20),
        ]:
            keep = objects & flag
            sub = classify(y[keep], pred[keep], len(labels))
            if label == 'in_vocab':
                ids = torch.tensor(schema['object_to_label'], dtype=torch.long)
                sub['all_macro_f1'] = avg(
                    torch.tensor([sub['per_class'][str(int(i))]['f1'] for i in ids])
                )
            sub.pop('per_class')
            obj[label] = sub
        result = dict(object_category=obj, category=classify(y, pred, len(labels)))
        error, valid, k, actual, estimate, fields = self.read('numeric')
        semantic, sk = self.read('semantic')
        for i, kind in enumerate((*KINDS, 'all')):
            rows = k == i if kind != 'all' else torch.ones_like(k, dtype=torch.bool)
            choose = sk == i if kind != 'all' else torch.ones_like(sk, dtype=torch.bool)
            ok = valid & rows[:, None]
            scores = geometry(error[ok[:, :3].all(1), :3])
            scores.update(
                semantic_cosine=avg(semantic[choose]),
                semantic_n=int(choose.sum()),
                numeric={
                    key: dict(mae=avg(error[:, j][ok[:, j]]), n=int(ok[:, j].sum()))
                    for j, key in enumerate(FIELDS)
                },
            )
            if kind == 'all':
                result.update(scores)
            else:
                result.setdefault('per_kind', {})[kind] = scores
        for start, key in [(0, 'coords_mae_m'), (3, 'size_mae_m')]:
            result[key] = avg(error[:, start : start + 3][valid[:, start : start + 3]])
        tp = (actual & estimate & fields).sum()
        a, b = (actual & fields).sum(), (estimate & fields).sum()
        result['validity'] = dict(
            n=int(fields.sum()), precision=ratio(tp, b), recall=ratio(tp, a), f1=ratio(2 * tp, a + b)
        )
        for key in ('kind', 'categorical', 'edge_type', 'relative_distance'):
            value = self.read(key)[0] if key in self.data else torch.empty(0)
            result[key + '_n'] = len(value)
            result[key + ('_mae_m' if key == 'relative_distance' else '_accuracy')] = avg(value)
        for key, attempted in self.attempts.items():
            fields = self.read('rank/' + key)
            if fields:
                columns = (
                    'strict_top1',
                    'expected_top1',
                    'top_set_hit',
                    'tie_rate',
                    'near_tie_rate',
                    'mrr_avg_rank',
                    'recall_at_1',
                    'recall_at_5',
                )
                groups = (
                    ('relation', 'candidate_count')
                    if key.startswith('link/')
                    else ('same_class', 'object_class', 'room')
                    if key == 'object_approach'
                    else ('class',)
                )
                report = retrieval(dict(zip(columns, fields)), dict(zip(groups, fields[len(columns) :])))
            else:
                report = dict(n=0, mrr_avg_rank=None)
            report.update(attempted=attempted, coverage=ratio(report['n'], attempted))
            result[key] = report
        for key in ('region', 'global', 'constant', 'scale'):
            if key in self.data:
                values = self.read(key)
                result[key] = content_metrics(*values, detailed)
                if key == 'region':
                    size = values[2].sum(1)
                    for name, keep in [
                        ('empty', size == 0),
                        ('small', (size > 0) & (size < 6)),
                        ('large', size >= 6),
                    ]:
                        result[key][name] = content_metrics(*(v[keep] for v in values), False)
        if 'stats' in self.data:
            estimate, actual = self.read('stats')
            result['global']['base_region_mae'] = avg((estimate - actual).abs())
        if 'region_baseline' in self.data:
            result['constant']['base_region_mae'] = avg(self.read('region_baseline')[0])
        for key in ('region_pair_region_only', 'region_pair_with_global'):
            if key in self.data:
                result[key] = classify(*self.read(key), 5)
        if not detailed:
            for value in result.values():
                if isinstance(value, dict):
                    value.pop('per_class', None)
        return result


def add_local(metrics, task, z, p, g, m, ids, samples, schema, gallery, clean, record):
    selection = torch.ones_like(m['sem']) if clean else m['sem']
    fields = torch.ones_like(g['valid']) if clean else m['fields']
    choose = selection & (g['eval_label'] >= 0)
    predicted = p['category'].argmax(1)
    metrics.add('category', g['eval_label'][choose], predicted[choose], g['kind'][choose])
    error = ((p['x'] - g['x']) * g['x'].new_tensor(schema['x']['std'])).abs()
    metrics.add('numeric', error, fields & g['valid'], g['kind'], g['valid'], p['valid'] > 0, fields)
    cosine = (p['semantic'] * F.normalize(g['text'].float(), dim=1)).sum(1)
    metrics.add('semantic', cosine[selection], g['kind'][selection])
    if clean:
        metrics.add('kind', p['kind'].argmax(1) == g['kind'])
        for j, logits in enumerate(p['categorical']):
            y = g['categorical'][:, j]
            metrics.add('categorical', (logits.argmax(1) == y)[y >= 2])
    metrics.add('edge_type', p['rel'].argmax(1) == g['rel'][ids])
    delta = (p['relative'][:, 3] - g['e'][ids, 3]).abs() * schema['e']['std'][3]
    metrics.add('relative_distance', delta[g['ev'][ids, 3]])
    desc = selection & (g['desc'] >= 0)
    y = g['desc'][desc]
    for key, vectors in [('description', p['semantic']), ('raw_text', g['text'])]:
        scores = similarity(vectors[desc], gallery)
        metrics.ranks(key, scores, F.one_hot(y, len(gallery)), len(y), groups=(y,))
    if record is not None:
        record.update(
            node_rows=choose.nonzero().flatten().tolist(),
            predicted=predicted[choose].tolist(),
            actual=g['eval_label'][choose].tolist(),
            link_mrr={},
        )
    for key, link in samples.items():
        device = z.device
        scores = torch.cat(
            [
                task.link_score(z, pairs.to(device), rel.to(device))
                for pairs, rel in zip(link['pairs'].split(32768, 1), link['relation'].split(32768))
            ]
        )
        ranks = metrics.ranks(
            'link/' + key,
            scores,
            link['positive'],
            link['attempted'],
            link['group'],
            (link['relation'][link['positive']], torch.bincount(link['group'])),
        )
        if record is not None and ranks:
            record['link_mrr'][key] = ranks['mrr_avg_rank'].tolist()


def add_heads(metrics, task, memory, targets, g, record, baselines, fused, weights):
    pairs = targets['region_pairs']
    pred = task.hierarchical(memory, pairs['pairs'])
    # A1 keeps G for feedback, but the independent readout heads receive no training.
    if not any(weights[k] for k in ('global_presence', 'global_count', 'global_stats')):
        pred.pop('global', None)
    for name, truth in [('region', targets['region']), ('global', targets['global_'])]:
        if name not in pred:
            continue
        logits, counts = pred[name]
        labels = (truth['counts'], truth['presence_valid'], truth['count_valid'])
        metrics.add(name, logits, counts, *labels)
        if record is not None:
            record[name] = dict(presence=(logits > 0).int().tolist(), counts=counts.expm1().tolist())
        if name == 'global':
            metrics.add('stats', pred['global_stats'].expm1(), truth['stats'])
            if baselines:
                constant = baselines['constant']
                scaled = baselines['scale'] * targets['coverage']['objects']
                metrics.add('constant', baselines['class_rate'] - 0.5, constant.log1p(), *labels)
                metrics.add('scale', scaled - 0.5, scaled.log1p(), *labels)
                metrics.add('region_baseline', (baselines['regions'] - truth['stats']).abs())
    key = 'region_pair_region_only'
    y = pairs['bucket']
    metrics.add(key, y, pred[key].argmax(1))
    if fused is not None:
        from .model import region_features

        features = region_features(
            memory.node_embeddings[memory.region_rows], pairs['pairs'], memory.global_tokens
        )
        metrics.add('region_pair_with_global', y, fused(features).argmax(1))
    data = targets['instance_pairs']
    scores = approach_scores(task, memory.node_embeddings, data)
    sizes = torch.bincount(data['group'])
    idx = data['pairs'][0, sizes.cumsum(0) - sizes]
    room = torch.full_like(g['kind'], -1)
    a, b = g['edge'][:, g['rel'] == RELATIONS.index('membership')]
    unique = torch.bincount(a, minlength=len(room)) == 1
    room[a[unique[a]]] = b[unique[a]]
    instance = metrics.ranks(
        'object_approach',
        scores,
        data['positive'],
        data['attempted'],
        data['group'],
        (data['hard'], g['label'][idx], room[idx]),
    )
    if record is not None:
        record.update(
            pair_bucket=y.tolist(),
            pair_prediction=pred[key].argmax(1).tolist(),
            approach={k: v.tolist() for k, v in instance.items()},
        )


def diagnostics(memory):
    dbg = memory.debug
    values = {k: float(v) for k, v in dbg.items() if k != 'gate'}
    if 'gate' in dbg:
        gate = dbg['gate'].float()
        values.update(
            gate_mean=float(gate.mean()),
            gate_quantiles=torch.quantile(gate.flatten(), gate.new_tensor([0.1, 0.5, 0.9])).tolist(),
        )
    tokens = memory.global_tokens
    if len(tokens) > 1:
        values['slot_cosines'] = similarity(tokens, tokens).tolist()
    return values


@torch.inference_mode()
def evaluate(
    task,
    dataset,
    cfg,
    device,
    view,
    scenes=None,
    writer=None,
    protocol=None,
    baselines=None,
    fused=None,
    mode='full',
):
    strict_matmul()
    task.eval()
    clean = view == 'clean'
    if view not in ('clean', 'masked'):
        raise ValueError(view)
    settings = cfg['training']
    protocol = protocol or settings['mask_protocol']
    aggregate, maps = Metrics(), {}
    slices = defaultdict(Metrics)
    gallery = dataset.gallery.to(device)
    for scene in scenes or dataset.scenes:
        metrics = Metrics()
        g = dataset.get(scene, device)
        if settings['mask_protocol'] == 'strict_semantic_mask_v1':
            g['text'] = g['strict_text']
        folds = dataset.candidates[scene]
        coverage = []
        for i, sample in enumerate(folds[:1] if clean else folds[1:]):
            mask = to_device(sample['mask'], device)
            ids = sample['ids'].to(device)
            v = visible(g, mask, mode, protocol)
            with precision(device, settings['precision']):
                memory = task.encoder(v)
                z = memory.node_embeddings
                p = task.predict(z, g['edge'][:, ids])
            if not all(torch.isfinite(x).all() for x in (z, memory.region_tokens, memory.global_tokens)):
                raise FloatingPointError(f'Nonfinite memory {scene}')
            record = dict(scene=scene, view=view, fold=i) if writer else None
            add_local(
                metrics, task, z, p, g, mask, ids, sample['links'], dataset.schema, gallery, clean, record
            )
            if clean:
                t = to_device(dataset.targets[scene], device)
                add_heads(metrics, task, memory, t, g, record, baselines or {}, fused, cfg['loss_weights'])
                debug = diagnostics(memory)
            else:
                held = mask['held']
                coverage.append(
                    dict(
                        edge_fraction=float(held.float().mean()),
                        groups=len(g['group'][held].unique()),
                        total_groups=g['pairs'],
                    )
                )
            if writer:
                writer.write(json.dumps(record, allow_nan=False) + '\n')
        report = metrics.result(dataset, False)
        report['coverage'] = dataset.targets[scene]['coverage']
        if clean:
            report['diagnostics'] = debug
            if 'global' in metrics.data:
                c = report['coverage']
                for label in (
                    'overlap' if c['multi_region_objects'] else 'single_membership',
                    'unassigned' if c['unassigned_objects'] else 'assigned',
                    'under_250_objects' if c['objects'] < 250 else 'at_least_250_objects',
                ):
                    slices[label].add('global', *metrics.read('global'))
        else:
            if report['semantic_n'] != len(g['kind']):
                raise ValueError('Incomplete evaluation masks')
            report['edge_masks'] = coverage
        maps[scene] = report
        aggregate.combine(metrics)
    grouped = {k: content_metrics(*v.read('global'), False) for k, v in slices.items()}
    return dict(
        view=view,
        folds=1 if clean else 5,
        pooled=aggregate.result(dataset, True),
        maps=maps,
        global_groups=grouped,
        classes=dataset.eval_classes,
        object_labels=dataset.schema['object_labels'],
        relations=RELATIONS,
        mask_protocol=protocol,
    )
