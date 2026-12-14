"""Offline sofa fusion diagnosis; never changes production configuration or calls a VLM.
Run from repository root. See --help and capture --help.
"""
import argparse
import base64
from collections import Counter
import copy
import inspect
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import types
import zipfile
import zlib

import numpy as np

FIELD = 'surface_voxels_25mm'
SOFA = 'sofa'
OLD = 'fdebd41'


def read_raw(path):
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.rsplit('/', 1)[-1] in ('raw-instances.json', 'raw_instances.json')]
            if len(names) != 1:
                raise ValueError(f'Expected exactly one raw-instances.json, got {names}')
            data = json.loads(z.read(names[0]))
    else:
        data = json.loads(path.read_text())
    meta = data if 'instances' in data else {}
    rows = data['instances'] if meta else data
    if not isinstance(rows, dict) or not rows:
        raise ValueError('Expected nonempty raw entity dictionary')
    for k, r in rows.items():
        if r.get('source') == 'sam31_rgbd' and len(r.get('attributes', [])) != 1:
            raise ValueError(f'{k}: fused input is not valid raw input')
    # Sofa is a measured 3-D object, not a point-only material landmark.
    rows = {k:r for k,r in rows.items() if r.get('source') == 'sam31_rgbd' and r.get('kind') == 'landmark' and r.get('localization_mode') not in ('point_only','semantic_point_only_v1')}
    if not rows or not any(r['attributes'][0]['values'].get(FIELD) for r in rows.values()):
        raise ValueError('No raw 25mm SAM surface observations')
    return rows, meta.get('object_policy'), meta.get('render_primary')


def reference(path):
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            idx = json.loads(z.read('fusion/fused-instances.index.json'))
            key = int(next(k for k,v in idx.items() if v['id'] == 's00167'))
            ply = z.read('fusion/fused-instances.ply')
        header, body = ply.split(b'end_header\n', 1)
        if b'format binary_little_endian 1.0' not in header or b'property int instance_id' not in header:
            raise ValueError('Unexpected historical PLY format')
        a = np.frombuffer(body, dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,)),('id','<i4')])
        q = np.floor(a['xyz'][a['id']==key].astype(float)/.025).astype(np.int64) + (1<<20)
        cells = set(map(int, (q[:,0]<<42)|(q[:,1]<<21)|q[:,2]))
    else:
        data = json.loads(Path(path).read_text())
        if data['voxel_m'] != .025 or data['instance_id'] != 's00167':
            raise ValueError('Wrong reference instance or grid')
        cells = set(map(int, data['cells']))
    if len(cells) != 12219:
        raise ValueError(f'Historical reference should contain 12219 cells, got {len(cells)}')
    return cells


def points(row):
    out = set()
    for a in row.get('attributes', []):
        v = a['values']
        if v.get(FIELD) and not v.get('possible_reflection'):
            out.update(map(int, np.frombuffer(zlib.decompress(base64.b64decode(v[FIELD])), dtype='<i8')))
    return out


def hints(row):
    return Counter(str(a['values'].get('discovery_category') or a['values'].get('proposal_hint') or a['values'].get('raw_category') or '').lower() for a in row.get('attributes', []))


def matched(rows, ref):
    result = {}
    for k, r in rows.items():
        p = points(r); n = len(p & ref)
        if n >= 20 and n/max(1,len(p)) >= .8:
            result[k] = {'id':k,'shared':n,'cells':len(p),'purity':n/len(p),'coverage':n/len(ref), 'hints':dict(hints(r)), 'views':len({a['frame'] for a in r['attributes']}), 'members':r.get('merged_entity_ids',[k]), 'refinement':r.get('fusion_surface_refinement')}
    return result


def historical_graph():
    name = 'cognitive_vln.pipeline._audit_fdebd41'
    m = types.ModuleType(name); m.__package__ = 'cognitive_vln.pipeline'; sys.modules[name] = m
    src = subprocess.check_output(['git','show',f'{OLD}:cognitive_vln/pipeline/mask_graph_fusion.py'], text=True)
    exec(compile(src, name, 'exec'), m.__dict__)
    return m


def run_graph(rows, target, variant, policy, render_primary):
    from cognitive_vln.pipeline import mask_graph_fusion as graph
    mod = historical_graph() if variant == 'historical' else graph
    rows = copy.deepcopy(rows)
    if variant == 'no-part-prompts':
        # A post-SAM diagnostic, NOT an equivalent reduced-vocabulary SAM run.
        rows = {k:r for k,r in rows.items() if not (k in target and set(hints(r)) & {'cushion','pillow'})}
    # Preserve production source separation if configured; compare all variants identically.
    if render_primary:
        domains = [{k:r for k,r in rows.items() if r['attributes'][0]['frame'].partition(':')[2].startswith('original_') == native} for native in (False,True)]
    else:
        domains = [rows]
    reports = []; result = {}; start = perf_counter()
    for group in domains:
        if not group: continue
        saved = mod._mask_memberships
        if variant == 'no-underseg-sofa':
            # Disable rejection only for reference-matched sofa masks, before
            # invalid-mask evidence removal; all other rules remain identical.
            ids = sorted(group)
            target_idx = {i for i,k in enumerate(ids) if k in target and SOFA in target[k]['hints']}
            source = inspect.getsource(saved)
            token = 'if n >= 3 and split >= 2 and split / n > .30:'
            if source.count(token) != 1:
                raise RuntimeError('Membership code changed: review diagnostic patch, no silent substitution')
            env = dict(mod.__dict__); env['_audit_target_idx'] = target_idx
            exec(compile(source.replace(token, 'if n >= 3 and split >= 2 and split / n > .30 and i not in _audit_target_idx:'), '<audit-only>', 'exec'), env)
            mod._mask_memberships = env['_mask_memberships']
        try:
            reports.append(mod._consolidate_mask_graph(group, policy))
        finally:
            mod._mask_memberships = saved
        result.update(group)
    return result, reports, perf_counter()-start


def summarize(rows, reports, ref, target, elapsed):
    hits = matched(rows, ref)
    sofas = sorted((x for x in hits.values() if SOFA in x['hints']),key=lambda x:-x['shared'])
    raw_sofa = {k for k,v in target.items() if SOFA in v['hints']}
    dropped = [x for r in reports for x in r.get('undersegment_observations',[]) if x['id'] in raw_sofa]
    found = set().union(*(set(x['members']) for x in sofas))
    best = sofas[0] if sofas else None
    # Also expose the most overlapping row irrespective of purity: a bad
    # over-merge must not disappear merely because it fails the 80% gate.
    top = None
    for k, row in rows.items():
        cells = points(row); n = len(cells & ref)
        if n and (top is None or n > top['shared']):
            top = {'id':k,'shared':n,'cells':len(cells),'purity':n/len(cells),'coverage':n/len(ref),'hints':dict(hints(row))}
    return {'seconds':elapsed,'all_fused_count':len(rows),'matched_sofa_count':len(sofas),'best':best, 'top_any_purity':top, 'sofa_candidates':sofas,'other_matched_candidates':sorted((x for x in hits.values() if SOFA not in x['hints']),key=lambda x:-x['shared']), 'raw_sofa_masks':len(raw_sofa),'raw_sofa_masks_in_sofa_candidates':len(raw_sofa&found),'undersegment_sofa':dropped,'surface_refinement':[r.get('surface_refinement',{}) for r in reports], 'blocked_distinct_count':sum(r.get('blocked_distinct_count',0) for r in reports), 'merges':sum(r.get('surface_merge_count',0) for r in reports)}


def run(args):
    rows, policy, render_primary = read_raw(args.raw); ref = reference(args.reference)
    target = matched(rows,ref)
    counts = Counter(h for v in target.values() for h in v['hints'])
    result = {'raw_path':str(args.raw),'reference_cells':len(ref),'raw_masks':len(rows),'target_masks':len(target),'target_hints':dict(counts),'target_raw':list(target.values()),'variants':{}}
    if not args.inspect_only:
        from cognitive_vln.pipeline.object_fusion import evidence_policy
        config=json.loads(Path(args.config).read_text())
        policy = policy if policy is not None else evidence_policy(config.get('mapping',{}))
        if render_primary is None: render_primary=config.get('mapping',{}).get('render_primary_instances',False)
        if args.source_policy != 'auto': render_primary=args.source_policy=='separate'
        result.update(code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty=subprocess.check_output(['git','status','--porcelain'],text=True).splitlines(),render_primary=render_primary,object_policy=policy)
        cases=[(v,rows) for v in args.variants]
        if args.keep_views:
            selected=json.loads(Path(args.keep_views).read_text())
            if not isinstance(selected,list) or not all(isinstance(x,str) for x in selected): raise ValueError('--keep-views must be a JSON list of exact frame:view strings')
            known={r['attributes'][0]['frame'] for r in rows.values()}
            if set(selected)-known: raise ValueError(f'Unknown frame refs: {sorted(set(selected)-known)[:10]}')
            subset={k:r for k,r in rows.items() if r['attributes'][0]['frame'] in set(selected)}
            if not subset: raise ValueError('Empty selected subset')
            cases.append(('selected-views',subset))
        if args.compare_render_only:
            cases.append(('render-only',{k:r for k,r in rows.items() if not r['attributes'][0]['frame'].partition(':')[2].startswith('original_')}))
        for variant, data in cases:
            if not data: raise ValueError(f'{variant}: no input observations')
            t={k:v for k,v in target.items() if k in data}
            output,reports,elapsed=run_graph(data,t,variant,policy,render_primary)
            summary=summarize(output,reports,ref,t,elapsed);summary['input_masks']=len(data)
            result['variants'][variant]=summary
            print(variant, json.dumps({k:summary[k] for k in ('seconds','matched_sofa_count','best','top_any_purity','raw_sofa_masks','undersegment_sofa')},ensure_ascii=False),flush=True)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    with open(args.output,'x') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print('saved',args.output,'target hints',dict(counts),flush=True)


def capture(args):
    from cognitive_vln.semantic import replay_objects
    old=replay_objects.consolidate_mapping_instances
    def intercept(entities,policy,frames,nodes,**kw):
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as f: json.dump({'instances':entities,'object_policy':policy,'render_primary':kw.get('render_primary',False)},f)
        print('Saved pre-fusion raw observations:',path,flush=True)
        if not args.continue_run: raise SystemExit(0)
        return old(entities,policy,frames,nodes,**kw)
    replay_objects.consolidate_mapping_instances=intercept
    argv=args.replay_args[1:] if args.replay_args[:1]==['--'] else args.replay_args
    try:
        if args.historical:
            from scripts import replay_historical_sam
            replay_historical_sam.main(argv)
        else: replay_objects.main(argv)
    finally: replay_objects.consolidate_mapping_instances=old


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('run');a.add_argument('--raw',required=True);a.add_argument('--reference',required=True);a.add_argument('--output',required=True);a.add_argument('--config',default='configs/main.json');a.add_argument('--inspect-only',action='store_true');a.add_argument('--source-policy',choices=('auto','joint','separate'),default='auto');a.add_argument('--keep-views');a.add_argument('--compare-render-only',action='store_true');a.add_argument('--variants',nargs='+',choices=('current','historical','no-part-prompts','no-underseg-sofa'),default=['current','historical','no-part-prompts','no-underseg-sofa'])
    b=sub.add_parser('capture');b.add_argument('--output',required=True);b.add_argument('--historical',action='store_true');b.add_argument('--continue-run',action='store_true');b.add_argument('replay_args',nargs=argparse.REMAINDER)
    args=p.parse_args(); (run if args.cmd=='run' else capture)(args)

if __name__=='__main__': main()
