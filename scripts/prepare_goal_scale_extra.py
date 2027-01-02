"""Prepare additional, previously unused ScaleVLN examples on the frozen train graphs.

One-time import and filtering, without any held-out navigation labels. The
executor, not an annotation of the building, determines every path segment.
"""

import argparse
import gzip
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from check_scale_instructions import END, PATTERN, VOCAB, category, evidence, normalize, ordered, turns
from cognitive_vln.map_policy.instruction_quality import stair_cue
from index_scale_routes import SOURCE, TRAIN, records
from keypoint_paths import PointIndex
from scale_map_candidates import reconstruct
from scale_map_sources import read, save


def index_source(base, out, archive):
    info = read(base / 'route-index.json')
    scenes = info['counts']
    if info['source'] != SOURCE or set(scenes) != set(read(base/'expanded/graphs.json')['splits']['train']):
        raise ValueError('Unexpected ScaleVLN training release')
    folder = out / 'by-scene'
    folder.mkdir(exist_ok=True)
    counts = Counter()
    with ZipFile(archive) as z, z.open(TRAIN) as stream, ExitStack() as stack:
        files = {sc: stack.enter_context((folder/(sc+'.jsonl')).open('w')) for sc in scenes}
        for i,r in enumerate(records(stream)):
            if i % 250000 == 0:
                print(i, flush=True)
                if (out/'user-paused.json').exists():
                    raise SystemExit(75)
            sc = r['scan']
            text, = r['instructions']
            if not text.strip() or not math.isfinite(r['heading']) or len(r['path']) < 2:
                raise ValueError('Invalid raw command')
            files[sc].write(json.dumps([i, r['path'], r['heading'], text, r['path_id']],
                                       separators=(',', ':')) + '\n')
            counts[sc] += 1
    if counts != scenes:
        raise ValueError('Incomplete ScaleVLN source')
    save(out/'counts.json', dict(counts=counts, rows=sum(counts.values()), archive=SOURCE))


def height_ok(text, clauses, xyz):
    cue = stair_cue(text)
    if not cue:
        return np.ptp(xyz) <= 1.6 and not any(map(stair_cue, clauses))
    z = xyz if cue == 'up' else -xyz
    return (z - np.minimum.accumulate(z)).max() >= .55


def stop_mention(text):
    """A final named referent or an explicit anaphoric stop with a preceding referent."""
    matches = [m for m in PATTERN.finditer(text) if VOCAB[m.group()]]
    if not matches:
        return
    m = matches[-1]
    clauses = [v.strip() for v in re.split(r'[.!?]', text) if v.strip()]
    if not clauses or not END.search(clauses[-1]):
        return
    # Do not interpret the last object passed as the requested destination.
    if re.search(r'\b(?:past|away from|out of|leave) (?:the |a )?$', text[:m.start()]):
        return
    suffix = text[m.end():]
    if re.search(r'[.!?]\s*\w', suffix) and not re.fullmatch(
            r'(?:stop|stand|wait|pause)(?: there| here)?', clauses[-1]):
        return
    return matches, clauses


def labels(text, matches, route, reliable, terminal, cue):
    """Map only supported spans to physical sites on this demonstrated route."""
    chunks = []
    cursor = 0
    for j,m in enumerate(matches):
        name = category(m.group())
        last = j == len(matches)-1
        if last:
            # Evidence near a final object is for the phrase, not a stop set.
            if name != terminal:
                raise ValueError('Mismatched terminal')
            step = len(route)-1
        else:
            if name not in reliable:
                continue
            distances = reliable[name]
            step = min(range(cursor,len(route)),key=lambda t:distances[route[t]])
            if distances[route[step]] > 2.:
                continue
            cursor = step
        chunks.append(dict(span=list(m.span()), name=name, step=step, kind='place'))
    if cue:
        m = re.search(r'\b(left|right|around|forward|straight)\b', text.split('.')[0])
        if m and (m[0] == cue or (cue == 'forward' and m[0] == 'straight')):
            chunks.append(dict(span=list(m.span()), name=cue, step=1, kind='motion'))
    return chunks


def annotate_prior(shards, out, sc, base, graph, geo, reliable, kind):
    """Recheck the old roster against the archive, and bind phrases in the live graph."""
    with (base/'candidates'/kind/(sc+'.jsonl')).open() as f:
        rows = {r['row']: r for r in map(json.loads, f)}
    counts = Counter(previous=len(rows))
    parts = {(p[0],p[-1]):p[1:] for p in geo['segments']}
    with (shards/'by-scene'/(sc+'.jsonl')).open() as src, (out/'rows'/(sc+'.jsonl')).open('w') as f:
        for i, path, heading, text, name in map(json.loads, src):
            counts['raw'] += 1
            if i not in rows:
                continue
            r = rows.pop(i)
            views = [geo['views'][v] for v in path]
            route = [views[0]]
            for a,b in zip(views, views[1:]):
                route.extend(parts[a,b])
            if (r['source_id'] != name or r['scene'] != sc or r['source'] != kind
                    or r['text'] != text or r['route'] != route
                    or r['rotation'] != [0., -math.sin(heading/2), 0., math.cos(heading/2)]):
                raise ValueError(f'Source mismatch in {sc}/{i}')
            text = ' '.join(text.lower().split())
            if normalize(text) in RESERVED:
                counts['reserved'] += 1
                continue
            matches = [m for m in PATTERN.finditer(text) if VOCAB[m.group()]]
            if not matches:
                counts['unmatched'] += 1
                continue
            terminal = category(matches[-1][0])
            clauses = [v.strip() for v in re.split(r'[.!?]', text) if v.strip()]
            cue, angle, ok = turns(clauses, heading, route, graph.xyz)
            distance = reliable[terminal][route[-1]] if terminal in reliable else math.inf
            if not ok or distance > 2.8:
                counts['unsupported'] += 1
                if counts['unsupported'] == 1:
                    print('Excluded', sc, i, terminal, distance, text, flush=True)
                continue
            chunks = labels(text, matches, route, reliable, terminal, cue)
            r.update(text=text, ordered=r['tier']=='ordered', cues=chunks, anchor=terminal,
                     anchor_m=round(float(distance), 4), turn=cue, angle_deg=round(angle, 2))
            counts.update(selected=1, multi=int(len(r['points'])>1), ordered=int(r['ordered']),
                          turn=int(bool(r['turn'])), phrases=len(chunks))
            f.write(json.dumps(r,separators=(',',':'))+'\n')
    if rows:
        raise ValueError('Missing ScaleVLN source rows')
    return sc, counts


def build_scene(job):
    base, shards, out, sc, spec, previous = job
    if (out/'user-paused.json').exists():
        raise SystemExit(75)
    kind = spec['kind']
    folder = base/'maps'/kind/sc
    geo, raw = read(folder/'geometry.json'), read(folder/'map.json')
    with (base/'expanded/data'/(sc+'.graph')).open('rb') as f:
        graph = pickle.load(f)
    if (spec['split'] != 'train' or spec['scene'] != sc or raw['source']['scene'] != sc
            or raw['source']['dataset_split'] != 'train' or raw['source']['annotations_from_instructions']
            or geo['ids'] != list(graph.ids[:spec["nodes"]])
            or not np.allclose(geo["xyz"], graph.xyz[:spec["nodes"]])
            or spec['nodes'] != len(graph.links) or spec['bindings'] <= 0):
        raise ValueError(f'Inconsistent training graph {sc}')
    index = PointIndex(graph)
    geo_only = SimpleNamespace(ids=geo['ids'])
    dist = np.stack([index.tree(a)[0] for a in range(len(index.rows))])
    full = evidence(raw, geo_only, dist, False)
    reliable = evidence(raw, geo_only, dist, True) if kind == 'auto' else full
    if previous:
        return annotate_prior(shards, out, sc, base, graph, geo, reliable, kind)
    # A second view helps corroborate provisional scan labels. No model
    # confidence threshold is ever used to declare a human navigation hit.
    supported = {k:v for k,v in raw['semantic']['entities'].items()
                 if kind == 'manual' or (v['confidence'] >= .55 and len(set(v['sites'])) >= 2)}
    reduced = dict(raw, semantic=dict(raw['semantic'], entities=supported))
    corroborated = evidence(reduced, geo_only, dist, False)
    old, prior = set(), set()
    with (base/'candidates'/kind/(sc+'.jsonl')).open() as src:
        for r in map(json.loads, src):
            old.add(r['row'])
            prior.add((r['route'][0], tuple(r['rotation']), normalize(r['text'])))
    counts = Counter()
    parts = {(p[0],p[-1]):p[1:] for p in geo['segments']}
    candidates = defaultdict(list)
    with (shards/'by-scene'/(sc+'.jsonl')).open() as stream:
        for line in stream:
            i, path, heading, text, name = json.loads(line)
            counts['raw'] += 1
            if i in old:
                counts['previous'] += 1
                continue
            text = ' '.join(text.lower().split())
            stop = stop_mention(text)
            if stop is None:
                continue
            matches, clauses = stop
            terminal = category(matches[-1][0])
            end = geo['views'].get(path[-1])
            if end is None or terminal not in full or full[terminal][end] > 2.8:
                continue
            counts['near'] += 1
            views = [geo['views'].get(a) for a in path]
            if None in views or len(set(views)) != len(views):
                continue
            start = views[0]
            if math.dist(graph.xyz[start],graph.xyz[end]) < 3. or not np.isfinite(dist[start,end]):
                continue
            route = [start]
            for a,b in zip(views,views[1:]):
                if (a,b) not in parts:
                    break
                route.extend(parts[a,b])
            if route[-1] != end or not 2 <= len(route)-1 <= 117 or len(set(clauses)) != len(clauses):
                continue
            cue, angle, ok = turns(clauses, heading, route, graph.xyz)
            if not ok or not height_ok(text, clauses, graph.xyz[route,1]):
                continue
            rotation = [0., -math.sin(heading/2), 0., math.cos(heading/2)]
            norm = normalize(text)
            ident = start, tuple(rotation), norm
            if norm in RESERVED or ident in prior:
                continue
            names = [category(m[0]) for m in matches]
            in_order = ordered(names, route, full)
            supported_end = terminal in corroborated and corroborated[terminal][end] <= 2.8
            close = full[terminal][end] <= 1.75
            # All extras require a real endpoint anchor on the exported map.
            # Single-view labels also require an independent route cue.
            if not supported_end and not (close and (cue or (in_order and len(set(names)) > 1))):
                continue
            points = reconstruct(index, route)
            if not points:
                continue
            chunks = labels(text, matches, route, reliable, terminal, cue)
            candidates[ident].append(dict(row=i, scene=sc, source=kind, source_id=name, text=text,
                rotation=rotation, route=route, points=points, stops=[end], cues=chunks,
                anchor=terminal, anchor_m=round(full[terminal][end], 4), corroborated=supported_end,
                ordered=in_order, turn=cue, angle_deg=round(angle, 2)))
    with (out/'rows'/(sc+'.jsonl')).open('w') as f:
        for group in candidates.values():
            if len({r['route'][-1] for r in group}) > 1:
                counts['ambiguous'] += len(group)
                continue
            r = group[0]
            counts.update(selected=1, multi=int(len(r['points'])>1), ordered=int(r['ordered']),
                          corroborated=int(r['corroborated']), turn=int(bool(r['turn'])),
                          phrases=len(r['cues']))
            f.write(json.dumps(r,separators=(',',':'))+'\n')
    return sc, counts


def prepare(base, shards, out, human, workers, previous=False):
    global RESERVED
    from check_scale_instructions import reserved
    from keypoint_paths import _routes

    groups = read(base/'expanded/graphs.json')
    graphs = groups['maps']
    prior = read(base/'candidates/inventory.json')
    human_ids = set(read(human/'graphs.json')['maps'])
    counts = read(shards/'counts.json')
    if (counts['archive'] != SOURCE or read(shards/'index.exit') or read(shards/'done.exit')
            or counts['counts'] != read(base/'route-index.json')['counts']
            or set(graphs) != set(counts['counts']) or set(graphs) != set(groups['splits']['train'])
            or any(k.split('-',1)[-1] in human_ids for k in graphs)
            or any(read(base/n/'done.exit') for n in ('expanded','confirm','replay','candidates'))):
        raise ValueError('Unverified ScaleVLN split or previous export')
    # Used only to exclude matched strings. No human commands, trajectories
    # or validation predictions enter the optimizer.
    RESERVED = reserved()
    english = Path('runs/vln_paper_data/simplevln/official/eval/data/vln_data/eval_data/rxr/val_unseen/val_unseen_guide_en.json.gz')
    with gzip.open(english) as f:
        for episode in json.load(f)['episodes']:
            RESERVED.add(normalize(episode['instruction']['instruction_text']))
    _routes()
    (out/'rows').mkdir(exist_ok=True)
    per_scene, total = {}, Counter()
    jobs = [(base, shards, out, k, graphs[k], previous) for k in sorted(graphs)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, c in pool.map(build_scene, jobs):
            n = prior['buildings'][k]
            if (c['raw'] != counts['counts'][k]
                    or c['previous'] != n.get('ordered',0) + n.get('endpoint_only',0)):
                raise ValueError('Inconsistent ScaleVLN source ID counts')
            per_scene[k] = dict(c)
            total.update(c)
            if c['selected']:
                total['buildings'] += 1
                total[graphs[k]['kind']] += c['selected']
            if len(per_scene)%100 == 0:
                print(len(per_scene),total,flush=True)
    if total['selected'] == 0 or total['previous'] != 238506:
        raise ValueError('Missing prior exclusions or new instructions')
    save(out/'inventory.json', dict(source=SOURCE, previous=previous, counts=total, scenes=per_scene))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('shards', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('human', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--previous', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.archive:
        index_source(args.base, args.shards, args.archive)
    else:
        prepare(args.base, args.shards, args.out, args.human, args.workers, args.previous)
