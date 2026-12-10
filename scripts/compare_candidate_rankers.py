#!/usr/bin/env python3
"""Compare pretrained CPU rankers on identical frozen-map initial-pose pools.

Uses archived successful first movements as a diagnostic, not oracle labels.
All models get the same query and route description; no model fine-tuning.
Model evaluation never consumes the archived selection or success outcome.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.reasoning.candidate_ranker import EttinRanker, FILES as ETTIN_FILES, MODEL_ID, REVISION
from replay_candidate_ranker import run

STATIC_FILES=('tokenizer.json','model.safetensors','config.json')
BERT_FILES=('tokenizer.json','onnx/model_quint8_avx2.onnx','config.json')
# Pinned public model releases; no remote model-code execution.
MODELS={
    'potion-2m': ('minishlab/potion-base-2M','389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da',1.89,STATIC_FILES,'static'),
    'potion-4m': ('minishlab/potion-base-4M','9b3cff412d30be9ae8603fe10224c224f3401869',3.78,STATIC_FILES,'static'),
    'tinybert-4m': ('cross-encoder/ms-marco-TinyBERT-L2-v2','81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc',4.39,BERT_FILES,'bert'),
    'blink-8m-int8': ('minishlab/blink-8M-int8','77b76fc18377f652b55eced0e361fe17f72ea71d',7.68,STATIC_FILES,'static'),
    'minilm-l2': ('cross-encoder/ms-marco-MiniLM-L2-v2','1b5cd67b15209f24824c50370e0397743aa9b787',15.6,BERT_FILES,'bert'),
    'ettin-17m': (MODEL_ID, REVISION,17.6,ETTIN_FILES,'ettin'),
}


class StaticRanker:
    def __init__(self, root):
        from model2vec import StaticModel
        self.model=StaticModel.from_pretrained(root)

    def score(self, query, passages):
        # Static map embeddings could be cached in deployment; measure cold
        # per-pool score time here, without a cross-task embedding cache.
        vectors=self.model.encode([query,*passages],normalize=True)
        return vectors[1:] @ vectors[0]


class BertRanker:
    def __init__(self, root, threads=2, batch_size=16, max_length=384):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        options=ort.SessionOptions()
        options.intra_op_num_threads=threads
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(root/'onnx/model_quint8_avx2.onnx'),options,providers=['CPUExecutionProvider'])
        self.tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=max_length,strategy='longest_first')
        self.tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        self.batch_size=batch_size

    def score(self, query, passages):
        output=[]
        for i in range(0,len(passages),self.batch_size):
            rows=self.tokenizer.encode_batch([(query,p) for p in passages[i:i+self.batch_size]])
            inputs={name:np.asarray([getattr(r,field) for r in rows],dtype=np.int64)
                    for name,field in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
            output.extend(self.session.run(['logits'],inputs)[0].ravel().tolist())
        return output


def get_model(name, root, *, download=False):
    repo,revision,params,files,kind=MODELS[name]
    root=Path(root)/name if name!='ettin-17m' else Path(root).parent/'ettin-reranker-17m-v1'
    for file in files:
        dest=root/file
        if not dest.exists():
            if not download: raise FileNotFoundError(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix(dest.suffix+'.part')
            urlretrieve(f'https://huggingface.co/{repo}/resolve/{revision}/{file}',temp)
            temp.replace(dest)
    weights=sum((root/f).stat().st_size for f in files if f.endswith(('.onnx','.safetensors')))
    model={'static':StaticRanker,'bert':BertRanker,'ettin':EttinRanker}[kind](root)
    return model,{'model':repo,'revision':revision,'parameters_m':params,'weight_bytes':weights,
                  'bundle_bytes':sum((root/f).stat().st_size for f in files),'kind':kind,
                  'file_sha256':{f:sha256((root/f).read_bytes()).hexdigest() for f in files}}


def pose_key(row,cfg):
    # Same pose and map plus candidate-related settings. The learned backend's
    # pool and trusted descriptions are independent of lexical task matches:
    # only trusted targets are rendered, gateway/resolution aren't rendered.
    return json.dumps([row['steps'][0]['position'],row['steps'][0]['rotation_xyzw'],cfg['evidence'],
                       cfg['mapping']['cell_m'],cfg['mapping']['floor_bin_m']],sort_keys=True)


def prepare(archive, previous, cache_file):
    """Reuse identical path descriptions, verifying repeated-pose cached examples."""
    previous_rows={r['episode']:r for path in previous for r in json.loads(Path(path).read_text())['episodes']}
    with ZipFile(archive) as z:
        data=json.loads(z.read('map/map.json'))
        floors=[Floor.load(f) for f in data['floor_maps']]
        nodes=data['geometry']['nodes']
        configs={}; groups=defaultdict(list)
        for name in sorted(n for n in z.namelist() if '/compact/episodes/' in n and n.endswith('.json')):
            row=json.loads(z.read(name))
            if not row['decisions']: continue
            split=name.split('/compact/episodes/')[0]
            if split not in configs: configs[split]=json.loads(z.read(split+'/protocol.json'))['settings']
            cfg=configs[split]
            groups[pose_key(row,cfg)].append((row,cfg))
        tasks=[]
        class DescribeOnly:
            def score(self,query,passages): return [0.]*len(passages)
        for i,group in enumerate(groups.values()):
            matches=[previous_rows[r['episode_id']] for r,_ in group if r['episode_id'] in previous_rows]
            if matches:
                first=matches[0]['ranking']
                descriptions={v['goal']:v['description'] for v in first['ranking']}
                for match in matches[1:]:
                    assert {v['goal']:v['description'] for v in match['ranking']['ranking']}==descriptions
                context=first['query'].removeprefix('Navigation instruction: '+matches[0]['instruction'].strip())
            else:
                row,cfg=group[0]
                _,rank,_=run(data,floors,cfg,row,DescribeOnly())
                if rank is None: raise ValueError(f'Unattached replay pose for {row["episode_id"]}')
                descriptions={v['goal']:v['description'] for v in rank['ranking']}
                context=rank['query'].removeprefix('Navigation instruction: '+row['instruction'].strip())
            assert context.startswith(' Current region: '), context
            goals=sorted(descriptions)
            print('pool',i+1,'/',len(groups),'nodes',len(goals),'tasks',len(group),'cached',bool(matches),flush=True)
            for row,cfg in group:
                first=row['decisions'][0]
                chosen=next((c for c in first['candidates'] if c['id']==first.get('selected_id')),None)
                historical=chosen['goal'] if chosen and chosen['kind'] in {'known','local'} else None
                endpoint=chosen['path'][-1] if historical else None
                near=[g for g in goals if endpoint is not None and g in nodes and
                      np.linalg.norm(np.asarray(nodes[g]['position'])-endpoint)<=1.0]
                # Endpoint distance is merely a diagnostic, never a ranking input.
                tasks.append({'episode':row['episode_id'],'trajectory_id':row['trajectory_id'],'instruction':row['instruction'],
                              'query':'Navigation instruction: '+row['instruction'].strip()+context,
                              'pool':[{ 'goal':g,'description':descriptions[g]} for g in goals],
                              'historical_success_3m':row['metrics']['sr'],'historical_first':historical,
                              'historical_candidate_ids':[c['goal'] for c in first['candidates'] if c['kind'] in {'known','local'}],
                              'within_1m_historical_endpoint':near})
    result={'archive':str(archive),'archive_sha256':sha256(Path(archive).read_bytes()).hexdigest(),
            'poses':len(groups),'tasks':sorted(tasks,key=lambda r:r['episode'])}
    Path(cache_file).parent.mkdir(parents=True,exist_ok=True)
    Path(cache_file).write_text(json.dumps(result,indent=2))
    return result


def summarize(tasks,rows):
    lookup={r['episode']:r for r in rows}
    if len(lookup)!=len(rows) or set(lookup)!={t['episode'] for t in tasks}:
        raise ValueError("incomplete or duplicate episode results")
    successful=[t for t in tasks if t['historical_success_3m'] and t['historical_first'] is not None]
    total=len(successful)
    def top(t,k): return lookup[t['episode']]['ordered'][:k]
    metrics={'historical_successful_tasks':total,
             'historical_first_in_pool':sum(t['historical_first'] in [r['goal'] for r in t['pool']] for t in successful),
             'exact_top8':sum(t['historical_first'] in top(t,8) for t in successful),
             'exact_top16':sum(t['historical_first'] in top(t,16) for t in successful),
             'near_endpoint_top8':sum(bool(set(t['within_1m_historical_endpoint'])&set(top(t,8))) for t in successful),
             'mean_candidate_count':mean(len(top(t,8)) for t in tasks),
             'sink_top8':sum('g00130' in top(t,8) for t in tasks if t['episode'] in {'10154','10155','10156'})}
    # Additional failure-focused diagnostic: references from a different
    # instruction for the same archived trajectory that actually succeeded.
    # A successful sibling's first movement is evidence of a useful option,
    # not the unique correct action or an oracle label.
    groups=defaultdict(list)
    for t in tasks:
        if 'trajectory_id' in t: groups[t['trajectory_id']].append(t)
    eligible=[t for t in tasks if not t['historical_success_3m'] and 'trajectory_id' in t
              and any(s['historical_success_3m'] and s['historical_first'] is not None
                      for s in groups[t['trajectory_id']])]
    if eligible:
        exact=near=0
        for t in eligible:
            siblings=[s for s in groups[t['trajectory_id']] if s['historical_success_3m'] and s['historical_first'] is not None]
            offered=set(top(t,8))
            exact+=bool(offered & {s['historical_first'] for s in siblings})
            near+=any(bool(offered & set(s['within_1m_historical_endpoint'])) for s in siblings)
        metrics.update(failed_with_successful_sibling=len(eligible),sibling_exact_top8=exact,sibling_near_top8=near)
    times=[r['seconds'] for r in rows if 'seconds' in r]
    if times: metrics.update(mean_seconds=mean(times),median_seconds=median(times))
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True)
    p.add_argument('--pool-cache',required=True)
    p.add_argument('--previous',nargs='*',default=[])
    p.add_argument('--output',required=True)
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--model-root',default='models/comparison')
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    if Path(args.pool_cache).is_file():
        cases=json.loads(Path(args.pool_cache).read_text())
        if cases['archive_sha256']!=sha256(Path(args.archive).read_bytes()).hexdigest(): raise ValueError('pool archive differs')
    else:
        cases=prepare(args.archive,args.previous,args.pool_cache)
    tasks=cases['tasks']
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    result={'archive':cases['archive'],'archive_sha256':cases['archive_sha256'],'poses':cases['poses'],'n':len(tasks),'models':{},'note':'initial pose only; historical success selection retention and endpoint proximity are proxies, not SR or ground-truth recall'}
    baseline=[{'episode':t['episode'],'ordered':t['historical_candidate_ids']} for t in tasks]
    result['models']['historical_rules']={'metrics':summarize(tasks,baseline),'episodes':baseline}
    for name in args.models:
        model,meta=get_model(name,args.model_root,download=args.download)
        warm=tasks[0]; model.score(warm['query'],[r['description'] for r in warm['pool'][:2]])
        scores=[]
        for i,t in enumerate(tasks):
            start=perf_counter(); values=np.asarray(model.score(t['query'],[r['description'] for r in t['pool']]),dtype=float); elapsed=perf_counter()-start
            if values.shape!=(len(t['pool']),) or not np.isfinite(values).all(): raise ValueError('invalid scores: '+name)
            order=sorted(range(len(values)),key=lambda j:(-values[j],t['pool'][j]['goal']))
            scores.append({'episode':t['episode'],'ordered':[t['pool'][j]['goal'] for j in order],
                           'scores':[float(values[j]) for j in order],'seconds':elapsed})
            if (i+1)%20==0: print(name,i+1,'/',len(tasks),flush=True)
        metrics=summarize(tasks,scores)
        result['models'][name]={'meta':meta,'metrics':metrics,'episodes':scores}
        output.write_text(json.dumps(result,indent=2))
        print(name,metrics,flush=True)


if __name__=='__main__': main()
