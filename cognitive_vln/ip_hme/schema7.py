"""Read schema-7 without modifying the map or asserting missing evidence.

Only native geometry_verified edges form the traversability graph. All other
relations are typed messages, never routes. IDs are metadata, not embeddings.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import torch

FEATURE_VERSION = 'ip-hme-schema7-navigation-3'
SCALAR_COUNT = 16
NODE_DIM = 2 * SCALAR_COUNT
COMPACT_PROTOCOL = 'navigation_only_geometry_semantics_v1'


def recorded_semantic_fact(record):
    """A retained map annotation, independent of historical review metadata."""
    return record['kind'] in ('region', 'object')


NODE_TYPES = {'geometry': 0, 'object': 1, 'region': 2, 'portal': 3, 'approach': 4}
EDGE_TYPES = {'geometry': 0, 'membership': 1, 'object_approach': 2, 'approach_geometry': 3,
              'portal_region': 4, 'portal_geometry': 5, 'semantic': 6, 'region_parent': 7}


def check_checkpoint_features(state):
    if state.get('feature_version') != FEATURE_VERSION:
        raise ValueError('incompatible navigation feature version; retrain with current IP-HME')


def semantic_attributes(row):
    """Keep semantic scalar facts, not audit/provenance attributes."""
    excluded = ('evidence', 'confidence', 'review', 'audit', 'observation', 'visibility',
                'source', 'status', 'verified', 'frame', 'image', 'mask', 'detection')
    def allowed(k):
        return isinstance(k, str) and not any(part in k.lower() for part in excluded)
    attrs = row.get('attributes') or {}
    result = {k: v for k, v in attrs.items()
              if allowed(k) and isinstance(v, (str, bool, int, float))} if isinstance(attrs, dict) else {}
    # Match the final-map exporter: retain resolved visual attributes, not their wrappers.
    visual = {**((row.get('vlm_annotation') or {}).get('visual_attributes') or {}),
              **(row.get('visual_attributes') or {})}
    for k, v in visual.items():
        if allowed(k) and isinstance(v, dict) and isinstance(v.get('value'), str):
            result.setdefault(k, v['value'])
    return result

def load_schema7(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 7 or not isinstance(data.get('geometry'), dict) or not isinstance(data.get('semantic'), dict):
        raise ValueError('expected schema-7 geometry and semantic sections')
    return data


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def xyz(row):
    p = row.get('position')
    if isinstance(p, (list, tuple)) and len(p) == 3 and all(number(v) is not None for v in p):
        return tuple(float(v) for v in p)
    return None


@dataclass
class MapGraph:
    features: torch.Tensor
    types: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    records: List[dict]
    lookup: Dict[Tuple[str, str], int]
    adjacency: Dict[int, List[Tuple[int, float]]]
    memberships: Dict[int, set]
    geometry_bindings: Dict[int, set]
    source: dict
    audit: dict


def tensorize(data):
    if data.get('schema_version') != 7:
        raise ValueError('expected schema 7')
    geo, sem = data['geometry'], data['semantic']
    regions = dict(sem.get('regions', {}))
    for rid, row in sem.get('region_groups', {}).items():
        if rid in regions: raise ValueError(f'duplicate region/group: {rid}')
        regions[rid] = row
    records, lookup, rows, types, edges, kinds = [], {}, [], [], [], []
    adjacency, memberships, bindings = {}, {}, {}
    audit = {'dangling_references': [], 'unverified_geometry_edges': 0}

    def add(kind, ident, row):
        key = (kind, str(ident))
        if key in lookup:
            raise ValueError(f'duplicate node {key}')
        i = len(records); lookup[key] = i; types.append(NODE_TYPES[kind]); rows.append(row)
        # Only fields consumed by the navigation encoder/query/decoder.
        raw = {k: row[k] for k in ('clearance_m', 'binding_status') if k in row}
        if kind == 'portal' and isinstance(row.get('description'), str):
            raw['description'] = row['description']
        if kind == 'region':
            raw['features'] = [x for x in (row.get('features') or []) if isinstance(x, str)]
        if kind in ('object', 'region'):
            raw['attributes'] = semantic_attributes(row)
        records.append({'kind': kind, 'id': str(ident), 'position': xyz(row), 'floor': row.get('floor'),
                        'category': row.get('category'), 'label': row.get('label'), 'name': row.get('name'),
                        'aliases': row.get('aliases') or [], 'raw_record': raw})
        memberships[i] = set(); bindings[i] = set()
        if kind == 'geometry':
            bindings[i].add(i)
            if (row.get('navigation_attributes') or {}).get('can_traverse') is not False:
                adjacency[i] = []
        return i

    def ref(kind, ident):
        return lookup.get((kind, str(ident))) if ident is not None else None

    def connect(a, b, kind, *, reverse=True):
        if a is None or b is None:
            audit['dangling_references'].append((a, b, kind)); return
        edges.append((a, b)); kinds.append(EDGE_TYPES[kind])
        if reverse and a != b:
            edges.append((b, a)); kinds.append(EDGE_TYPES[kind])

    sections = [('geometry', geo.get('nodes', {})), ('object', sem.get('entities', {})),
                ('region', regions), ('portal', sem.get('portals', {}))]
    for kind, section in sections:
        for ident, row in sorted(section.items()):
            if kind == 'object' and row.get('status') == 'rejected':
                continue
            add(kind, ident, row)
    if not adjacency:
        raise ValueError('map has no geometry nodes')
    for ident, row in geo.get('edges', {}).items():
        a, b = ref('geometry', row.get('from')), ref('geometry', row.get('to'))
        length = number(row.get('length_m'))
        verified = row.get('status') == 'geometry_verified' and length is not None and length > 0 and a in adjacency and b in adjacency
        if verified and a is not None and b is not None:
            connect(a, b, 'geometry', reverse=False)
            adjacency[a].append((b, length))  # preserve directed export edges
        else:
            audit['unverified_geometry_edges'] += 1

    for ident, row in regions.items():
        r = ref('region', ident); memberships[r].add(r)
        for n in row.get('nodes', []):
            g = ref('geometry', n); connect(g, r, 'membership')
            if g is not None:
                memberships[g].add(r); bindings[r].add(g)
        if row.get('parent_region') is not None:
            connect(r, ref('region', row['parent_region']), 'region_parent')
    for ident, row in geo.get('nodes', {}).items():
        g = ref('geometry', ident)
        for rid in row.get('regions', []):
            r = ref('region', rid)
            if r is not None and r not in memberships[g]:
                connect(g, r, 'membership'); memberships[g].add(r); bindings[r].add(g)
    for ident, row in sem.get('entities', {}).items():
        o = ref('object', ident)
        if o is None: continue
        r = ref('region', row.get('region'))
        if r is not None:
            connect(o, r, 'membership'); memberships[o].add(r)
        for idx, target in enumerate(row.get('targets', [])):
            g = ref('geometry', target.get('node'))
            if g not in adjacency or (geo['nodes'][str(target['node'])].get('navigation_attributes') or {}).get('can_stop') is False:
                continue
            if target.get('kind', 'near_landmark') not in ('near_landmark', 'threshold'):
                continue
            if target.get('kind', 'near_landmark') == 'near_landmark' and target.get('approach_quality') not in (None, 'near'):
                continue
            a = add('approach', f'{ident}:{idx}', target)
            connect(o, a, 'object_approach'); connect(a, g, 'approach_geometry')
            memberships[a].update(memberships[o])
            if g is not None:
                bindings[a].add(g); bindings[o].add(g)
                records[a]['position'] = records[g]['position']; records[a]['floor'] = records[g]['floor']
    for ident, row in sem.get('portals', {}).items():
        p = ref('portal', ident)
        for rid in row.get('connections', []):
            r = ref('region', rid); connect(p, r, 'portal_region')
            if r is not None: memberships[p].add(r)
        for n in row.get('anchors', []):
            g = ref('geometry', n); connect(p, g, 'portal_geometry')
            if g is not None: bindings[p].add(g)
    for ident, row in sem.get('relations', {}).items():
        if row.get('type') == 'visible_from': continue
        def resolve(key):
            candidates = [ref(k, key) for k in ('object', 'region', 'portal', 'geometry')]
            found = [i for i in candidates if i is not None]
            return found[0] if len(found) == 1 else None
        a, b = resolve(row.get('subject')), resolve(row.get('object'))
        connect(a, b, 'semantic', reverse=False)
    # 16 navigation scalars + 16 validity flags. No observation or review channels.
    features = torch.zeros(len(records), NODE_DIM)
    for i, (record, row) in enumerate(zip(records, rows)):
        p = record['position']
        if record['kind'] == 'region' and p is None:
            points = [records[g]['position'] for g in sorted(bindings[i]) if records[g]['position'] is not None]
            if points:
                p = tuple(sum(q[j] for q in points)/len(points) for j in range(3))
                record['position'] = p; record['position_source'] = 'derived_region_node_centroid'
        vals = [None]*SCALAR_COUNT
        if p is not None: vals[:3] = [math.tanh(v/20) for v in p]
        for j, (key, scale) in enumerate([('clearance_m', 2), ('area_m2', 100),
                                          ('approach_range_m', 5), ('object_range_m', 10)], start=3):
            v = number(row.get(key)); vals[j] = math.tanh(v/scale) if v is not None else None
        vals[7:10] = [math.log1p(len(memberships[i]))/4, math.log1p(len(bindings[i]))/8,
                      math.log1p(len(adjacency.get(i, [])))/4]
        vals[10] = float(record['floor'] is not None)
        extent = row.get('landmark_extent') or row.get('extent') or {}
        size = extent.get('size_xyz_m')
        if isinstance(size, (list, tuple)) and len(size) == 3:
            for j,v in enumerate(size):
                if number(v) is not None: vals[11+j] = math.tanh(float(v)/5)
        if record['kind'] == 'geometry':
            nav = row.get('navigation_attributes') or {}
            vals[14:16] = [float(nav.get('can_traverse') is not False), float(nav.get('can_stop') is not False)]
        for j,v in enumerate(vals):
            if v is not None: features[i,j] = v; features[i,SCALAR_COUNT+j] = 1
    # Coalesce duplicate typed edges, not parallel relation types.
    triples = sorted(set((a,b,k) for (a,b),k in zip(edges,kinds)))
    edge_index = torch.tensor([(a,b) for a,b,k in triples], dtype=torch.long).reshape(-1,2).T.contiguous()
    edge_type = torch.tensor([k for a,b,k in triples], dtype=torch.long)
    return MapGraph(features, torch.tensor(types, dtype=torch.long), edge_index, edge_type, records, lookup,
                    adjacency, memberships, bindings, data.get('source', {}), audit)


def collate_maps(graphs):
    if not graphs: raise ValueError('empty batch')
    b, n = len(graphs), max(len(g.records) for g in graphs)
    features = torch.zeros(b,n,NODE_DIM); types = torch.zeros(b,n,dtype=torch.long)
    pad = torch.ones(b,n,dtype=torch.bool); edges=[]; kinds=[]
    for i,g in enumerate(graphs):
        m = len(g.records); features[i,:m] = g.features; types[i,:m] = g.types; pad[i,:m] = False
        edges.append(g.edge_index + i*n); kinds.append(g.edge_type)
    return {'node_features':features,'node_types':types,'node_mask':pad,
            'edge_index':torch.cat(edges,dim=1),'edge_type':torch.cat(kinds)}
