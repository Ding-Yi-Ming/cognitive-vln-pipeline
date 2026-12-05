#!/usr/bin/env python3
"""Offline rule/model fusion and clause-level candidate ablation, with a fixed top-8 budget.

No runtime navigator, mapping, Qwen, or task-completion policy is changed.
Historical successful first nodes are evaluated only after candidate selection.
"""
import argparse
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np

from compare_candidate_rankers import get_model, summarize

# Clause boundaries only, not a landmark vocabulary or a destination matcher.
_ACTIONS=r'walk|go|move|head|turn|veer|take|continue|follow|pass|cross|enter|exit|leave|stop|wait|stand|proceed|return|keep|step|bear'
_BREAK=re.compile(r'[.!?;]+|(?:,\s*)?\b(?:and\s+then|then|afterwards)\b\s*|(?:,\s*)?\band\s+(?=(?:'+_ACTIONS+r')\b)|,\s*(?=(?:'+_ACTIONS+r')\b)',re.IGNORECASE)
_NO_DESTINATION=re.compile(r'^(?:stop|wait|stand)(?:\s+(?:right\s+)?(?:here|there))?$',re.IGNORECASE)


def split_instruction(instruction):
    pieces=[p.strip(' ,') for p in _BREAK.split(instruction.strip()) if p.strip(' ,')]
    # A purely deictic stop command has no route/landmark to retrieve. This
    # does not suppress STOP from the main decision model in any way.
    meaningful=[p for p in pieces if not _NO_DESTINATION.fullmatch(p)]
    return meaningful or pieces or [instruction.strip()]


def ordered_union(*sequences,limit=None):
    result=[]; seen=set()
    for rows in sequences:
        for node in rows:
            if node not in seen:
                result.append(node);seen.add(node)
                if limit is not None and len(result)>=limit:return result
    return result


def merge_rules(rules,learned,rule_quota=6,budget=8):
    """Preserve the rule prefix; fill remaining slots with ranked unique nodes.

    The quota is a maximum, not a forced count; if rules offer fewer, use
    learned candidates. This is selection only, not a new geometric gate.
    """
    return ordered_union(rules[:rule_quota],learned,rules[rule_quota:],limit=budget)


def round_robin(rankings):
    """One node from each ordered clause per round, no cross-clause score mixing."""
    result=[];seen=set(); cursors=[0 for _ in rankings]
    while True:
        changed=False
        for i,rows in enumerate(rankings):
            while cursors[i]<len(rows) and rows[cursors[i]] in seen:cursors[i]+=1
            if cursors[i]<len(rows):
                node=rows[cursors[i]];cursors[i]+=1;result.append(node);seen.add(node);changed=True
        if not changed:break
    return result


def split_rank(model,task,*,preceding_context=False):
    instruction=task['instruction'].strip(); context=task['query'].removeprefix('Navigation instruction: '+instruction)
    if not context.startswith(' Current region: '):raise ValueError('missing shared task context')
    passages=[p['description'] for p in task['pool']]
    nodes=[p['goal'] for p in task['pool']]
    clauses=split_instruction(instruction)
    ranks=[]
    for i,clause in enumerate(clauses):
        query='Navigation instruction: '+clause
        if preceding_context and i>0:
            query+='. Previous instruction step: '+clauses[i-1]
        scores=np.asarray(model.score(query+context,passages),dtype=float)
        if scores.shape!=(len(nodes),) or not np.isfinite(scores).all():raise ValueError('invalid scores')
        ranks.append([nodes[i] for i in sorted(range(len(nodes)),key=lambda i:(-scores[i],nodes[i]))])
    return clauses,ranks,round_robin(ranks)


def evaluate_variants(tasks,full_rows,split_rows=None):
    full={r['episode']:r for r in full_rows}
    split={r['episode']:r for r in (split_rows or [])}
    variants={s:[] for s in ('rules_fill','rules6_model2','rules4_model4')}
    if split_rows is not None:
        variants.update({s:[] for s in ('split_only','rules6_split2','rules4_split4','rules_fill_split')})
    for t in tasks:
        eid=t['episode']; rules=t['historical_candidate_ids']; ranked=full[eid]['ordered']
        for key,quota in [('rules_fill',8),('rules6_model2',6),('rules4_model4',4)]:
            variants[key].append({'episode':eid,'ordered':merge_rules(rules,ranked,quota)})
        if split_rows is not None:
            sr=split[eid]
            variants['split_only'].append({'episode':eid,'ordered':sr['ordered'],'seconds':sr['seconds']})
            for key,quota in [('rules6_split2',6),('rules4_split4',4),('rules_fill_split',8)]:
                variants[key].append({'episode':eid,'ordered':merge_rules(rules,sr['ordered'],quota)})
    return {key:{'metrics':summarize(tasks,rows),'episodes':rows} for key,rows in variants.items()}


def endpoint_order(rankings):
    # At a tight candidate budget retain an early step and the final step,
    # instead of using every available slot on the beginning of the route.
    if len(rankings)<=2:return round_robin(rankings)
    return round_robin([rankings[0],rankings[-1],*rankings[1:-1]])


def model_mix(full,steps):
    # Alternate evidence complementary by construction: the full instruction
    # and the clause-specific independently ranked proposals. No score scales
    # are compared or mixed and duplicate node IDs consume no extra slots.
    return round_robin([full,steps])


def contextual_variants(tasks,full_rows,with_context):
    lookup={r['episode']:r for r in full_rows}; ctx={r['episode']:r for r in with_context}
    names=['context_split_only','context_endpoints_only','rules6_context2','rules4_context4',
           'rules6_endpoints2','rules4_endpoints4','rules6_full1_context1','rules5_full_context3','rules4_full_context4']
    rows={name:[] for name in names}
    for t in tasks:
        eid=t['episode']; rule=t['historical_candidate_ids']; full=lookup[eid]['ordered']; c=ctx[eid]
        split=c['ordered']; endpoints=endpoint_order(c['clause_rankings']); mixed=model_mix(full,endpoints)
        choices={'context_split_only':split,'context_endpoints_only':endpoints,
                 'rules6_context2':merge_rules(rule,split,6),'rules4_context4':merge_rules(rule,split,4),
                 'rules6_endpoints2':merge_rules(rule,endpoints,6),'rules4_endpoints4':merge_rules(rule,endpoints,4),
                 'rules6_full1_context1':merge_rules(rule,mixed,6),'rules5_full_context3':merge_rules(rule,mixed,5),
                 'rules4_full_context4':merge_rules(rule,mixed,4)}
        for name in names:rows[name].append({'episode':eid,'ordered':choices[name]})
    return {name:{'metrics':summarize(tasks,rs),'episodes':rs} for name,rs in rows.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool-cache',required=True)
    p.add_argument('--full-results',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--model-root',default='models/comparison')
    p.add_argument('--split-models',nargs='+',default=['potion-2m','potion-4m','tinybert-4m','blink-8m-int8'])
    p.add_argument('--context-models',nargs='*',default=[])
    args=p.parse_args()
    pool=json.loads(Path(args.pool_cache).read_text());full=json.loads(Path(args.full_results).read_text())
    if full['archive_sha256']!=pool['archive_sha256']:raise ValueError('pool and full results differ')
    tasks=pool['tasks']; out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    result={'archive_sha256':pool['archive_sha256'],'n':len(tasks),'poses':pool['poses'],
            'note':'all variants use initial pose; rule prefix from archived actual rule options; exact/near metrics are historical proxies; not SR','models':{}}
    for name,entry in full['models'].items():
        if name=='historical_rules':continue
        splits=None
        model=None
        if name in args.split_models or name in args.context_models:
            model,meta=get_model(name,args.model_root)
        if name in args.split_models:
            splits=[]
            for i,task in enumerate(tasks):
                start=perf_counter(); clauses,ranks,order=split_rank(model,task);secs=perf_counter()-start
                splits.append({'episode':task['episode'],'clauses':clauses,'clause_rankings':[r[:8] for r in ranks],
                               'ordered':order,'seconds':secs})
                if (i+1)%20==0:print('split',name,i+1,'/',len(tasks),flush=True)
        variants=evaluate_variants(tasks,entry['episodes'],splits)
        result['models'][name]={'variants':variants,'split_details':splits}
        if splits: result['models'][name]['mean_clauses']=mean(len(s['clauses']) for s in splits)
        if name in args.context_models:
            context_rows=[]
            for i,task in enumerate(tasks):
                start=perf_counter(); clauses,ranks,order=split_rank(model,task,preceding_context=True);secs=perf_counter()-start
                context_rows.append({'episode':task['episode'],'clauses':clauses,'clause_rankings':ranks,
                                     'ordered':order,'seconds':secs})
                if (i+1)%20==0:print('context',name,i+1,'/',len(tasks),flush=True)
            variants.update(contextual_variants(tasks,entry['episodes'],context_rows))
            result['models'][name]['context_details']=context_rows
        out.write_text(json.dumps(result,indent=2))
        print(name,{k:{m:v['metrics'][m] for m in ('exact_top8','near_endpoint_top8','sink_top8')} for k,v in variants.items()},flush=True)


if __name__=='__main__':main()
