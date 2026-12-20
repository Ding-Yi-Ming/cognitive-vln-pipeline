"""Generate fixed candidates from map records before training. Never inspect a representation."""

import random
from collections import defaultdict

import numpy as np
import torch

from .common import dump, load, read, save
from .config import EVAL, TARGETS, identity
from .data import KINDS, RELATIONS, SPLITS
from .dataset import Dataset, file_version
from .objectives import sample_edges
from .targets import build_targets, transitions
from .views import clean_mask, masks


class Pools:
    def __init__(self, g):
        self.kinds = g['kind'].tolist()
        self.edges, self.rel = g['edge'].T.tolist(), g['rel'].tolist()
        self.coords = g['coordinates'].numpy()
        self.valid = g['valid'][:, :3].all(1).numpy()
        self.pool, self.known = defaultdict(list), defaultdict(set)
        rooms = defaultdict(set)
        for i, k in enumerate(self.kinds):
            self.pool[k].append(i)
            if k == KINDS.index('region'):
                rooms[i].add(i)
        for (a, b), r in zip(self.edges, self.rel):
            self.known[a, r].add(b)
            if RELATIONS[r] == 'membership':
                rooms[a].add(b)
        for (a, b), r in zip(self.edges, self.rel):
            if RELATIONS[r] == 'object_approach':
                rooms[b].update(rooms[a])
            if RELATIONS[r] == 'portal_region':
                rooms[a].add(b)
        self.rooms = rooms
        self.adjacent, _ = transitions(g, g['base_region'].nonzero().flatten().tolist())
        self.near = defaultdict(set)
        for i, regions in rooms.items():
            for room in regions:
                self.near[room, self.kinds[i]].add(i)
        self.distance = {}

    def candidates(self, ids, protocol, seed):
        rng = random.Random(seed)
        chosen, group, positive, relations, queries = [], [], [], [], []
        if protocol == 'all_same_type':
            ids = ids[:32]
        for i in ids.tolist():
            a, b = self.edges[i]
            r, kind = self.rel[i], self.kinds[b]
            blocked = self.known[a, r] | {a}
            pool = self.pool[kind]
            if protocol == 'hard_same_region':
                # Match the true endpoint's local context. Region destinations use adjacent rooms.
                near = set()
                for room in self.rooms[b]:
                    near.update(self.near[room, kind])
                    if kind == KINDS.index('region'):
                        near.update(self.adjacent.get(room, ()))
                pool = sorted(near)
            if protocol == 'hard_distance':
                if not self.valid[a] or not self.valid[b]:
                    continue
                key = a, kind
                if key not in self.distance:
                    values = np.asarray(pool)
                    values = values[self.valid[values]]
                    dist = np.linalg.norm(self.coords[values] - self.coords[a], axis=1)
                    order = np.argsort(dist, kind='stable')
                    self.distance[key] = (dist[order], values[order])
                dist, values = self.distance[key]
                target = np.linalg.norm(self.coords[a] - self.coords[b])
                j = int(dist.searchsorted(target))
                width = len(blocked) + 4
                indices = range(max(0, j - width), min(len(dist), j + width))
                pool = [int(values[l]) for l in sorted(indices, key=lambda l: abs(dist[l] - target))]
            if protocol == 'legacy_5':
                trial = rng.choices(pool, k=32)
                neg = list(dict.fromkeys(x for x in trial if x not in blocked))[:4]
                if len(neg) < 4:
                    available = [x for x in pool if x not in blocked]
                    if len(available) < 4:
                        continue
                    neg = rng.sample(available, 4)
            else:
                neg = [x for x in pool if x not in blocked]
                if protocol == 'hard_same_region':
                    neg = rng.sample(neg, min(len(neg), 4))
                if protocol == 'hard_distance':
                    neg = neg[:4]
            if not neg:
                continue
            order = [b] + neg
            rng.shuffle(order)
            for c in order:
                chosen.append((a, c))
                group.append(len(queries))
                relations.append(r)
                positive.append(c == b)
            queries.append(i)
        return dict(
            pairs=torch.tensor(chosen, dtype=torch.long).reshape(-1, 2).T.contiguous(),
            group=torch.tensor(group, dtype=torch.long),
            relation=torch.tensor(relations, dtype=torch.long),
            positive=torch.tensor(positive, dtype=torch.bool),
            query=torch.tensor(queries, dtype=torch.long),
            seed=seed,
            attempted=len(ids),
        )


def make_sets(g, cfg, scene_index):
    settings, evaluation = cfg['training'], cfg['evaluation']
    base = evaluation['fixed_candidate_seed'] + scene_index * 100
    pools = Pools(g)
    result = []
    for i in range(6):
        m = clean_mask(g) if i == 0 else masks(g, base, i - 1, edge_rate=settings['edge_mask_rate'])
        eligible = m['held'] if i else ~m['held']
        ids = sample_edges(g, eligible, settings['pair_budget'], base + 10 + i)
        links = {
            key: pools.candidates(ids, key, base + 20 + i) for key in evaluation['candidate_protocols']
        }
        result.append(dict(mask=m, ids=ids, links=links))
    return result


def contract(dataset, cfg, kind):
    audit = read(dataset.root / 'audit.json')
    inputs = {k: v for k, v in dataset.versions.items() if k.startswith('graphs/') or k.endswith('.json')}
    protocol = dict(
        version=TARGETS,
        schema=identity(dataset.schema),
        inputs=inputs,
        scope='direct_recorded_members',
        graph='recorded_region_transitions_v1',
        splits=audit['splits'],
        seed=cfg['evaluation']['fixed_candidate_seed'],
    )
    if kind == 'candidates':
        protocol.update(
            version=EVAL,
            strategies=cfg['evaluation']['candidate_protocols'],
            edge_rate=cfg['training']['edge_mask_rate'],
            budget=cfg['training']['pair_budget'],
            folds=5,
            order='source_order_cpu',
            near_tie_eps=1e-6,
        )
    return protocol


def generate(root, out, cfg, kind, name='neobert'):
    out.mkdir(parents=True, exist_ok=True)
    report, vocab = {}, None
    for split in SPLITS:
        data = Dataset(root, split, name, vocabulary=vocab)
        vocab = data.vocabulary
        protocol = contract(data, cfg, kind)
        manifest = dict(protocol=protocol, protocol_id=identity(protocol), files={})
        for i, scene in enumerate(data.scenes):
            g = data.graphs[scene]
            if kind == 'candidates':
                value = make_sets(g, cfg, i)
            else:
                value = build_targets(g, data.schema, protocol['seed'])
                report[scene] = dict(split=split, nodes=len(g['kind']), **value['coverage'])
            if kind != 'validate':
                path = out / f'{scene}.pt'
                save(
                    path,
                    dict(
                        scene=scene,
                        node_ids=data.ids[scene],
                        protocol_id=manifest['protocol_id'],
                        data=value,
                    ),
                )
                manifest['files'][scene] = file_version(path)
        if kind != 'validate':
            dump(out / f'{split}.json', manifest)
        print(kind, split, len(data.scenes), flush=True)
    return dict(vocabulary=vocab, maps=report, splits=protocol['splits'], graph=protocol['graph'])


def attach(dataset, cfg, kind, manifest_path):
    manifest = read(manifest_path)
    expected = contract(dataset, cfg, kind)
    if (
        manifest['protocol'] != expected
        or manifest['protocol_id'] != identity(expected)
        or set(manifest['files']) != set(dataset.scenes)
    ):
        raise ValueError(f'Incompatible {kind} manifest')
    data = {}
    for scene in dataset.scenes:
        path = manifest_path.parent / f'{scene}.pt'
        if file_version(path) != manifest['files'][scene]:
            raise ValueError(f'Changed {kind} file: {path}')
        bundle = load(path)
        if (
            bundle['scene'] != scene
            or bundle['node_ids'] != dataset.ids[scene]
            or bundle['protocol_id'] != manifest['protocol_id']
        ):
            raise ValueError('Mismatched node order or protocol')
        data[scene] = bundle['data']
    setattr(dataset, kind, data)
    return identity(manifest)
