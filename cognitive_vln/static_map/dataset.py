"""Portable use of the submitted tensor caches; never require old absolute paths."""
from pathlib import Path

import torch

from .common import load, read
from .data import DISCRETE, EDGE_FIELDS, FIELDS, KINDS, PROTOCOL, RELATIONS, SPLITS, fit
from .text import CHECKPOINTS, DESCRIPTIONS, strict_contract, strip_features
from .views import inputs


def file_version(path):
    stat = Path(path).stat()
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def supplied_ids(root):
    """Preserve the publisher's declared identities as provenance, not local checksums."""
    manifest = root.parent / "SHA256SUMS.txt"
    if not manifest.is_file() or root.name != "prepared":
        return {}
    entries = {}
    for line in manifest.read_text().splitlines():
        identity, name = line.split(maxsplit=1)
        if name.startswith("prepared/"):
            entries[name.removeprefix("prepared/")] = identity
    return entries


def check_splits(audit):
    splits = audit["splits"]
    if set(splits) != set(SPLITS) or audit["fit_split"] != "train":
        raise ValueError("Expected train-only statistics and the official splits")
    seen = set()
    for split, (_, count) in SPLITS.items():
        scenes = splits[split]
        if len(scenes) != count or len(set(scenes)) != count or seen.intersection(scenes):
            raise ValueError(f"Invalid count or repeated building in {split}")
        seen.update(scenes)
    if seen != set(audit["maps"]):
        raise ValueError("Audit map list differs from the split manifest")


def check_graph(g, audit):
    n, e = audit['nodes'], audit['edges']
    if (len(g['ids']) != n or g['kind'].shape != (n,) or g['edge'].shape != (2, e)
            or g['rel'].shape != (e,) or g['x'].shape != (n, len(FIELDS))
            or g['e'].shape != (e, len(EDGE_FIELDS)) or g['valid'].shape != g['x'].shape
            or g['ev'].shape != g['e'].shape or len(g['attrs']) != n or len(g['labels']) != n
            or any(len(row) != len(DISCRETE) for row in g['attrs'])
            or g['edge'].min() < 0 or g['edge'].max() >= n or g['rel'].min() < 0
            or g['rel'].max() >= len(RELATIONS) or g['kind'].min() < 0 or g['kind'].max() >= len(KINDS)
            or not torch.isfinite(g['x']).all() or not torch.isfinite(g['e']).all()):
        raise ValueError(f"Invalid graph tensors: {g['source']['scene']}")
    a, b = g['edge']
    pairs, group = torch.unique(a.minimum(b) * n + a.maximum(b), return_inverse=True)
    if g['pairs'] != len(pairs) or not torch.equal(group, g['group']):
        raise ValueError("Invalid masking groups for parallel/reverse edges")


def move(g, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in g.items()}


class Dataset:
    def __init__(self, root, split, name, strict=False, vocabulary=None):
        self.root, self.name, self.split = Path(root), name, split
        self.schema = read(self.root / 'schema.json')
        audit = read(self.root / 'audit.json')
        check_splits(audit)
        self.scenes = list(audit['splits'][split])
        names = ['schema.json', 'audit.json', 'descriptions.json', 'text_index.pt',
                 f'{name}.pt'] + [f'graphs/{s}.pt' for s in self.scenes]
        if strict:
            names.append(f'{name}.strict.pt')
        declared = supplied_ids(self.root)
        self.versions = {p: dict(**file_version(self.root / p), declared_id=declared.get(p))
                         for p in names}
        if (self.schema['protocol'] != PROTOCOL or tuple(self.schema['fields']) != FIELDS
                or tuple(self.schema['relations']) != RELATIONS
                or tuple(self.schema['discrete']) != DISCRETE
                or tuple(self.schema['kinds']) != KINDS
                or tuple(self.schema['edge_fields']) != EDGE_FIELDS):
            raise ValueError('Unsupported input schema; do not silently change cached fields')
        index = load(self.root / 'text_index.pt')
        cache = load(self.root / f'{name}.pt')
        self.meta, self.gallery = cache['metadata'], cache['gallery'].float()
        if ((self.meta['checkpoint'], self.meta['revision']) != CHECKPOINTS[name]
                or read(self.root / 'descriptions.json') != DESCRIPTIONS
                or not self.meta['frozen'] or self.meta['normalization'] != 'L2'
                or self.meta['pooling'] != 'attention mask mean excluding special tokens'
                or cache['vectors'].shape != (len(index['texts']), self.meta['dimension'])
                or self.gallery.shape != (len(DESCRIPTIONS), self.meta['dimension'])
                or not torch.isfinite(self.gallery).all()):
            raise ValueError('Frozen model metadata / text table mismatch')
        if strict:
            stripped = [strip_features(t) for t in index['texts']]
            clean = load(self.root / f'{name}.strict.pt')
            if (clean['contract'] != strict_contract(self.meta, stripped)
                    or clean['vectors'].shape != cache['vectors'].shape
                    or not torch.isfinite(clean['vectors']).all()):
                raise ValueError('Invalid strict text cache')
        self.graphs, self.ids, self.sources = {}, {}, {}
        self.eval_classes = self.schema['labels'].copy()
        raws = {}
        for scene in self.scenes:
            g = load(self.root / 'graphs' / f'{scene}.pt')
            check_graph(g, audit['maps'][scene])
            row = index['rows'][scene]
            if (row['ids'] != g['ids'] or len(set(g['ids'])) != len(g['ids'])
                    or row['text_index'].shape != (len(g['ids']),)
                    or row['text_index'].min() < 0 or row['text_index'].max() >= len(index['texts'])
                    or g['source']['split'] != split or g['source']['scene'] != scene
                    or [index['texts'][i] for i in row['text_index'].tolist()] != g['texts']):
                raise ValueError(f'Node/text alignment failure: {scene}')
            self.eval_classes.extend(sorted(set(filter(None, g['labels'])) - set(self.eval_classes)))
            raws[scene] = g
        if split == 'train':
            fitted = fit(list(raws.values()))
            for key, expected in fitted.items():
                if key in ('x', 'e'):
                    for stat in ('mean', 'std'):
                        if not torch.allclose(torch.tensor(expected[stat], dtype=torch.float64),
                                              torch.tensor(self.schema[key][stat], dtype=torch.float64),
                                              rtol=1e-9, atol=1e-10):
                            raise ValueError(f"Wrong train statistics: {key}.{stat}")
                elif expected != self.schema[key]:
                    raise ValueError(f"Wrong train schema: {key}")
        if split == 'train' or vocabulary is None:
            from collections import Counter
            scenes = audit['splits']['train']
            counts = Counter()
            for scene in scenes:
                raw = raws.get(scene) or load(self.root / 'graphs' / f'{scene}.pt')
                counts.update(v for v,k in zip(raw['labels'],raw['kind'].tolist())
                              if k == KINDS.index('object') and v)
            vocabulary = dict(object_labels=sorted(counts),
                              object_to_label=[self.schema['labels'].index(k) for k in sorted(counts)],
                              object_frequency=dict(counts))
        self.schema.update(vocabulary)
        self.vocabulary = vocabulary
        lookup = {value: i for i, value in enumerate(self.eval_classes)}
        for scene, g in raws.items():
            vectors = cache['vectors'][index['rows'][scene]['text_index']].float()
            if not torch.isfinite(vectors).all():
                raise ValueError(f'Nonfinite text cache: {scene}')
            batch = inputs(g, self.schema, vectors)
            if strict:
                batch['strict_text'] = clean['vectors'][index['rows'][scene]['text_index']].float()
            batch['eval_label'] = torch.tensor([lookup.get(x, -1) for x in g['labels']])
            self.graphs[scene] = batch
            self.ids[scene], self.sources[scene] = g['ids'], g['source']

    def get(self, scene, device):
        return move(self.graphs[scene], device)

    def class_weights(self):
        if self.split != 'train':
            raise ValueError('Class weights require training buildings')
        counts = torch.zeros(len(self.schema['labels']))
        for g in self.graphs.values():
            y = g['label']
            counts += torch.bincount(y[y >= 0], minlength=len(counts))
        weights = counts.clamp_min(1).rsqrt()
        return weights / weights.mean()
