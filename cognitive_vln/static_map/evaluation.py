"""Separate clean reconstruction and masked recovery; decoder-aligned text retrieval."""
from contextlib import nullcontext
import math
import torch
from torch.nn import functional as F
from .data import FIELDS, KINDS
from .model import masks, clean_mask
from .objectives import region_contents, sample_edges, sample_links


def precision(device, mode):
    if device.type == 'cuda' and mode == 'bf16':
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 unsupported; set precision="fp32" in the config')
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


def safe_ratio(a, b):
    return float(a / b) if b else None


def classification(confusion):
    count = confusion.sum(1); predicted = confusion.sum(0); active = count > 0
    n = int(count.sum())
    if not n:
        return dict(n=0, accuracy=None, macro_f1=None, per_class={})
    f1 = 2 * confusion.diag() / (count + predicted).clamp_min(1)
    return dict(n=n, accuracy=float(confusion.diag().sum() / n),
                macro_f1=float(f1[active].mean()),
                per_class={str(i): dict(n=int(count[i]), f1=float(f1[i]))
                           for i in active.nonzero().flatten().tolist()})


class Accumulator:
    def __init__(self, classes):
        self.classes = classes
        self.conf = torch.zeros(len(classes), len(classes), dtype=torch.float64)
        self.objects = self.conf.clone()
        self.err = torch.zeros(len(KINDS), len(FIELDS), dtype=torch.float64)
        self.n = torch.zeros_like(self.err)
        self.sem_sum, self.sem_n = torch.zeros(len(KINDS)), torch.zeros(len(KINDS))
        self.relative_sum = self.relative_n = 0
        self.edge_correct = self.edge_n = 0
        self.kind_correct = self.kind_n = 0
        self.attr_correct = self.attr_n = 0
        self.tp = self.fp = self.fn = self.valid_n = 0
        self.desc_correct = self.desc_rr = self.desc_n = 0
        self.raw_desc_correct = self.raw_desc_rr = 0
        self.link_correct = self.link_rr = self.link_n = self.link_attempted = 0
        self.link_width = None
        self.room_count = self.room_tp = self.room_pred = self.room_true = 0

    def add(self, task, z, p, g, m, ids, links, schema, gallery, clean):
        selection = torch.ones_like(g['kind'], dtype=torch.bool) if clean else m['sem']
        fields = torch.ones_like(g['valid']) if clean else m['fields']
        valid = fields & g['valid']
        target, pred = g['eval_label'], p['category'].argmax(1)
        for confusion, choose in [(self.conf, selection & (target >= 0)),
                                  (self.objects, selection & (target >= 0) & (g['kind'] == KINDS.index('object')))]:
            counts = torch.bincount((target[choose] * len(self.classes) + pred[choose]).cpu(),
                                   minlength=len(self.classes) ** 2).reshape(confusion.shape)
            confusion += counts
        scale = z.new_tensor(schema['x']['std'], dtype=torch.float32)
        error = ((p['x'].float() - g['x']) * scale).abs()
        cosine = (p['semantic'] * F.normalize(g['text'].float(), dim=1)).sum(1)
        for kind in range(len(KINDS)):
            keep = g['kind'] == kind
            v = valid & keep[:, None]
            self.err[kind] += (error * v).sum(0).double().cpu()
            self.n[kind] += v.sum(0).cpu()
            choose = selection & keep
            self.sem_sum[kind] += cosine[choose].sum().cpu()
            self.sem_n[kind] += choose.sum().cpu()
        actual, estimate = g['valid'][fields], (p['valid'] > 0)[fields]
        self.valid_n += actual.numel()
        self.tp += int((actual & estimate).sum())
        self.fp += int((~actual & estimate).sum())
        self.fn += int((actual & ~estimate).sum())
        if clean:
            logits, contents = region_contents(task, z, g)
            present = contents.bool()
            valid_rooms = present.any(dim=1, keepdim=True)
            guessed = (logits > 0) & valid_rooms
            self.room_count += int(valid_rooms.sum())
            self.room_tp += int((guessed & present).sum())
            self.room_pred += int(guessed.sum())
            self.room_true += int(present.sum())
            self.kind_correct += int((p['kind'].argmax(1) == g['kind']).sum())
            self.kind_n += len(z)
            for j, logits in enumerate(p['categorical']):
                ok = g['categorical'][:, j] >= 2
                self.attr_correct += int((logits.argmax(1)[ok] == g['categorical'][ok, j]).sum())
                self.attr_n += int(ok.sum())
        if len(ids):
            self.edge_correct += int((p['rel'].argmax(1) == g['rel'][ids]).sum())
            self.edge_n += len(ids)
            v = g['ev'][ids, 3]
            error_r = (p['relative'][:, 3] - g['e'][ids, 3]).abs() * schema['e']['std'][3]
            self.relative_sum += float(error_r[v].sum()); self.relative_n += int(v.sum())
        choose = selection & (g['desc'] >= 0)
        if choose.any():
            # Both sides in THIS frozen text model's space, not heterogeneous graph paths.
            y = g['desc'][choose]
            for vectors, raw in [(p['semantic'][choose], False), (g['text'][choose], True)]:
                with torch.autocast(device_type=z.device.type, enabled=False):
                    scores = F.normalize(vectors.float(), dim=1) @ F.normalize(gallery.float(), dim=1).T
                target_score = scores.gather(1, y[:, None])
                rank = 1 + (scores > target_score).sum(1) + .5 * ((scores == target_score).sum(1) - 1)
                correct, rr = int((rank == 1).sum()), float(rank.reciprocal().sum())
                if raw:
                    self.raw_desc_correct += correct; self.raw_desc_rr += rr
                else:
                    self.desc_correct += correct; self.desc_rr += rr
            self.desc_n += int(choose.sum())
        self.link_attempted += links['attempted']
        self.link_width = links['width']
        if links['groups']:
            scores = task.link_score(z, links['pairs'], links['relation']).reshape(-1, links['width'])
            target_score = scores[:, :1]
            rank = 1 + (scores[:, 1:] > target_score).sum(1) + .5 * (scores[:, 1:] == target_score).sum(1)
            self.link_correct += int((rank == 1).sum()); self.link_rr += float(rank.reciprocal().sum())
            self.link_n += len(rank)

    def result(self):
        errors, counts = self.err.sum(0), self.n.sum(0)
        per_kind = {}
        for i, kind in enumerate(KINDS):
            per_kind[kind] = dict(
                semantic_cosine=safe_ratio(self.sem_sum[i], self.sem_n[i]),
                semantic_n=int(self.sem_n[i]),
                numeric={key: dict(mae=safe_ratio(self.err[i, j], self.n[i, j]), n=int(self.n[i, j]))
                         for j, key in enumerate(FIELDS)})
        width = self.link_width
        return dict(region_contents=dict(n=self.room_count,
                        micro_f1=safe_ratio(2*self.room_tp, self.room_true+self.room_pred)),
                    category=classification(self.conf), object_category=classification(self.objects),
                    numeric={key: dict(mae=safe_ratio(errors[i], counts[i]), n=int(counts[i]))
                             for i, key in enumerate(FIELDS)},
                    coords_mae_m=safe_ratio(errors[:3].sum(), counts[:3].sum()),
                    size_mae_m=safe_ratio(errors[3:6].sum(), counts[3:6].sum()),
                    relative_distance_n=self.relative_n,
                    relative_distance_mae_m=safe_ratio(self.relative_sum, self.relative_n),
                    per_kind=per_kind,
                    validity=dict(n=self.valid_n, precision=safe_ratio(self.tp, self.tp + self.fp),
                                  recall=safe_ratio(self.tp, self.tp + self.fn),
                                  f1=safe_ratio(2*self.tp, 2*self.tp + self.fp + self.fn)),
                    kind_n=self.kind_n, kind_accuracy=safe_ratio(self.kind_correct, self.kind_n),
                    categorical_n=self.attr_n, categorical_accuracy=safe_ratio(self.attr_correct, self.attr_n),
                    edge_type=dict(accuracy=safe_ratio(self.edge_correct, self.edge_n), n=self.edge_n,
                                   warning='Endpoint-type shortcut; excluded from checkpoint score'),
                    description=dict(top1=safe_ratio(self.desc_correct, self.desc_n),
                                     mrr=safe_ratio(self.desc_rr, self.desc_n), n=self.desc_n,
                                     raw_text_top1=safe_ratio(self.raw_desc_correct, self.desc_n),
                                     raw_text_mrr=safe_ratio(self.raw_desc_rr, self.desc_n)),
                    recorded_links=dict(top1=safe_ratio(self.link_correct, self.link_n),
                                        mrr=safe_ratio(self.link_rr, self.link_n), n=self.link_n,
                                        attempted=self.link_attempted, candidates=width,
                                        skipped=self.link_attempted - self.link_n,
                                        coverage=safe_ratio(self.link_n, self.link_attempted),
                                        random_top1=1/width if width else None,
                                        random_mrr=sum(1/i for i in range(1, width+1))/width if width else None,
                                        scope='sampled recorded-map adjacency, not physical traversability'))


@torch.inference_mode()
def evaluate(task, dataset, cfg, device, view, folds=1):
    task.eval()
    if view not in ('clean', 'masked'):
        raise ValueError(view)
    aggregate = Accumulator(dataset.eval_classes); per_map = {}
    gallery = dataset.gallery.to(device)
    for i, scene in enumerate(dataset.scenes):
        local = Accumulator(dataset.eval_classes)
        g = dataset.get(scene, device)
        for fold in range(1 if view == 'clean' else folds):
            m = clean_mask(g) if view == 'clean' else masks(g, 110000+i, fold,
                         cfg['node_mask_rate'], cfg['edge_mask_rate'])
            eligible = torch.ones_like(g['rel'], dtype=torch.bool) if view == 'clean' else m['held']
            ids = sample_edges(g, eligible, cfg['pair_budget'], 210000+i*10+fold)
            links = sample_links(g, ids, cfg['link_negatives'], 310000+i*10+fold)
            with precision(device, cfg['precision']):
                z = task.encoder(g, None if view == 'clean' else m)
                p = task.predict(z, g['edge'][:, ids])
                for accumulator in (local, aggregate):
                    accumulator.add(task, z, p, g, m, ids, links, dataset.schema, gallery, view == 'clean')
        per_map[scene] = local.result()
        if view == 'masked' and folds == 5 and int(local.sem_n.sum()) != len(g['kind']):
            raise ValueError(f'Incomplete node coverage: {scene}')
    return dict(view=view, folds=1 if view == 'clean' else folds,
                pooled=aggregate.result(), maps=per_map, classes=dataset.eval_classes)


def selection_score(clean, masked):
    """Predeclared validation-only score. NOT an accuracy or navigation success rate."""
    a = clean['pooled']['object_category']['macro_f1']
    b = clean['pooled']['coords_mae_m']
    c = masked['pooled']['recorded_links']['mrr']
    if any(x is None or not math.isfinite(x) for x in (a, b, c)):
        raise ValueError('Selection metric has no eligible samples; inspect coverage, do not fill with zero')
    return .5*a + .25/(1 + b/1.0) + .25*c
