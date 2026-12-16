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

FEATURE_VERSION = 'ip-hme-schema7-compact-2'
COMPACT_PROTOCOL = 'navigation_only_geometry_semantics_v1'


def recorded_semantic_fact(record):
    # Compact export deliberately omits review status; retained facts are map
    # annotations, not a claim of visual confirmation or physical ground truth.
    raw = record['raw_record']
    return (record.get('retained_navigation_fact', False) or record['status'] in ('confirmed','corrected','gpt_observed')) and not any(raw.get(s) for s in ('requires_instance_review','requires_gpt_confirmation','requires_external_review')) and not (raw.get('vlm_annotation') or {}).get('requires_external_review')
NODE_TYPES = {'geometry': 0, 'object': 1, 'region': 2, 'portal': 3, 'approach': 4, 'view': 5}
EDGE_TYPES = {'geometry': 0, 'membership': 1, 'object_approach': 2, 'approach_geometry': 3,
              'portal_region': 4, 'portal_geometry': 5, 'semantic': 6, 'view_object': 7,
              'view_geometry': 8, 'region_parent': 9, 'unverified_geometry': 10}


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
    compact = data.get('source', {}).get('navigation_map_protocol') == COMPACT_PROTOCOL
    regions = dict(sem.get('regions', {}))
    for rid, row in sem.get('region_groups', {}).items():
        if rid in regions: raise ValueError(f'duplicate region/group: {rid}')
        regions[rid] = row
    records, lookup, rows, types, edges, kinds = [], {}, [], [], [], []
    adjacency, memberships, bindings = {}, {}, {}
    audit = {'dangling_references': [], 'unverified_geometry_edges': 0, 'approach_records_without_verified_visibility': 0}

    def add(kind, ident, row):
        key = (kind, str(ident))
        if key in lookup:
            raise ValueError(f'duplicate node {key}')
        i = len(records); lookup[key] = i; types.append(NODE_TYPES[kind]); rows.append(row)
        refs = row.get('evidence_refs') or ([row['evidence_ref']] if row.get('evidence_ref') else [])
        records.append({'kind': kind, 'id': str(ident), 'position': xyz(row), 'floor': row.get('floor'),
                        'category': row.get('category'), 'label': row.get('label'), 'name': row.get('name'),
                        'aliases': row.get('aliases') or [], 'status': row.get('status'), 'source': row.get('source'),
                        'confidence': row.get('confidence'), 'evidence_refs': list(refs),
                        'retained_navigation_fact': compact and kind in ('region','object') and row.get('status') is None,
                        'raw_record': row})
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
        connect(a, b, 'geometry' if verified else 'unverified_geometry', reverse=False)
        if verified and a is not None and b is not None:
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
            a = add('approach', f'{ident}:{idx}', target)
            connect(o, a, 'object_approach'); connect(a, g, 'approach_geometry')
            memberships[a].update(memberships[o])
            if g is not None:
                bindings[a].add(g); bindings[o].add(g)
                records[a]['position'] = records[g]['position']; records[a]['floor'] = records[g]['floor']
            # A binding is a candidate only, never a visibility label.
            # Only the explicit source flag is recorded; no new visual label.
            if target.get('visibility_method') in (None, 'not_verified') or target.get('requires_visual_confirmation'):
                audit['approach_records_without_verified_visibility'] += 1
        for idx, view in enumerate(row.get('views', [])):
            v = add('view', f'{ident}:{idx}', view)
            connect(v, o, 'view_object'); g = ref('geometry', view.get('node'))
            if g is not None:
                connect(v, g, 'view_geometry'); bindings[v].add(g)
            memberships[v].update(memberships[o])
    for ident, row in sem.get('portals', {}).items():
        p = ref('portal', ident)
        for rid in row.get('connections', []):
            r = ref('region', rid); connect(p, r, 'portal_region')
            if r is not None: memberships[p].add(r)
        for n in row.get('anchors', []):
            g = ref('geometry', n); connect(p, g, 'portal_geometry')
            if g is not None: bindings[p].add(g)
    for ident, row in sem.get('relations', {}).items():
        def resolve(key):
            candidates = [ref(k, key) for k in ('object', 'region', 'portal', 'geometry')]
            found = [i for i in candidates if i is not None]
            return found[0] if len(found) == 1 else None
        a, b = resolve(row.get('subject')), resolve(row.get('object'))
        connect(a, b, 'semantic', reverse=False)
        # Preserve relation type, status and source independently of message type.
    audit['semantic_relations'] = sem.get('relations', {})
    audit['geometry_edges'] = geo.get('edges', {})
    # Features: 32 normalized scalar values + 32 validity flags. No ID features.
    features = torch.zeros(len(records), 64)
    for i, (record, row) in enumerate(zip(records, rows)):
        p = record['position']
        if record['kind'] == 'region' and p is None:
            points = [records[g]['position'] for g in sorted(bindings[i]) if records[g]['position'] is not None]
            if points:
                p = tuple(sum(q[j] for q in points)/len(points) for j in range(3))
                record['position'] = p; record['position_source'] = 'derived_region_node_centroid'
        vals = [None]*32
        if p is not None: vals[:3] = [math.tanh(v/20) for v in p]
        for j, (key, scale) in enumerate([('clearance_m', 2), ('area_m2', 100), ('confidence', 1),
                                          ('approach_range_m', 5), ('object_range_m', 10)], start=3):
            v = number(row.get(key)); vals[j] = math.tanh(v/scale) if v is not None else None
        vals[8:12] = [math.log1p(len(memberships[i]))/4, math.log1p(len(bindings[i]))/8,
                      math.log1p(len(record['evidence_refs']))/8, math.log1p(len(adjacency.get(i, [])))/4]
        # Floor IDs may be strings; never encode identifier values as features.
        vals[12] = float(record['floor'] is not None)
        if 'status' in row: vals[13] = float(row['status'] == 'confirmed')
        if 'binding_status' in row: vals[14] = float(row['binding_status'] == 'verified_crossing')
        if 'requires_visual_confirmation' in row: vals[15] = float(bool(row['requires_visual_confirmation']))
        extent = row.get('landmark_extent') or row.get('extent') or {}
        size = extent.get('size_xyz_m')
        if isinstance(size, (list, tuple)) and len(size) == 3:
            for j,v in enumerate(size):
                if number(v) is not None: vals[16+j] = math.tanh(float(v)/5)
        for j,v in enumerate(vals):
            if v is not None: features[i,j] = v; features[i,32+j] = 1
    # Coalesce duplicate typed edges, not parallel relation types.
    triples = sorted(set((a,b,k) for (a,b),k in zip(edges,kinds)))
    edge_index = torch.tensor([(a,b) for a,b,k in triples], dtype=torch.long).reshape(-1,2).T.contiguous()
    edge_type = torch.tensor([k for a,b,k in triples], dtype=torch.long)
    return MapGraph(features, torch.tensor(types, dtype=torch.long), edge_index, edge_type, records, lookup,
                    adjacency, memberships, bindings, data.get('source', {}), audit)


def collate_maps(graphs):
    if not graphs: raise ValueError('empty batch')
    b, n = len(graphs), max(len(g.records) for g in graphs)
    features = torch.zeros(b,n,64); types = torch.zeros(b,n,dtype=torch.long)
    pad = torch.ones(b,n,dtype=torch.bool); edges=[]; kinds=[]
    for i,g in enumerate(graphs):
        m = len(g.records); features[i,:m] = g.features; types[i,:m] = g.types; pad[i,:m] = False
        edges.append(g.edge_index + i*n); kinds.append(g.edge_type)
    return {'node_features':features,'node_types':types,'node_mask':pad,
            'edge_index':torch.cat(edges,dim=1),'edge_type':torch.cat(kinds)}
