"""Synthetic size buckets; measured timings, no VLN claims.

By default measures graph encoding, deterministic query prep, read-only model,
end-to-end dynamic query (prep+read), peak RSS/CUDA memory, tensor cache bytes.
Language tokens are synthetic precomputed tensors, not MiniLM runtime.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import resource
import statistics
import tempfile
import time
import torch
from .schema7 import tensorize,collate_maps
from .query import prepare_query
from .model import IPHME
from .cache import cached_encode


def synthetic_map(n):
    # Exactly n nodes: geometry and region/object, no simulated evidence labels.
    count=max(2,int(n*.8)); nr=max(1,(n-count)//2); no=n-count-nr
    geo={}; edges={}; regions={}; entities={}
    for i in range(nr):
        regions[f'r{i}']={'category':'room','label':'room','nodes':[], 'floor':0,'status':'geometry_only'}
    for i in range(count):
        ident=f'g{i}'; rid=f'r{min(nr-1,i*nr//count)}'
        geo[ident]={'position':[i*.25,0,0],'floor':0,'clearance_m':.4,'regions':[rid]}; regions[rid]['nodes'].append(ident)
        if i:
            for a,b in ((f'g{i-1}',ident),(ident,f'g{i-1}')):
                edges[f'{a}>{b}']={'from':a,'to':b,'length_m':.25,'status':'geometry_verified'}
    for i in range(no):
        j=i*count//max(1,no); rid=geo[f'g{j}']['regions'][0]
        entities[f's{i}']={'category':'chair' if i%2==0 else 'table','region':rid,'position':geo[f'g{j}']['position'],'status':'synthetic'}
    return {'schema_version':7,'geometry':{'nodes':geo,'edges':edges},'semantic':{'regions':regions,'entities':entities,'portals':{},'relations':{}},'source':{'synthetic':True}}


def percentile(x,p):
    return sorted(x)[max(0,math.ceil(p*len(x))-1)]


def run(sizes,repeats,device):
    torch.manual_seed(173); torch.set_num_threads(1); device=torch.device(device); model=IPHME().to(device).eval()
    rows=[]
    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)
    def measured(fn):
        sync(); t=time.perf_counter(); out=fn(); sync(); return out,(time.perf_counter()-t)*1000
    with tempfile.TemporaryDirectory() as tmp,torch.no_grad():
        for n in sizes:
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            payload=synthetic_map(n); graph,tensor_ms=measured(lambda:tensorize(payload)); batch={k:v.to(device) for k,v in collate_maps([graph]).items()}
            assert len(graph.records)==n
            text=torch.randn(1,12,384,device=device); textpad=torch.zeros(1,12,dtype=torch.bool,device=device)
            def prep():
                q=prepare_query(graph,'Walk through the room to the chair.',[0,0,0],0.)
                return {k:v.unsqueeze(0).to(device) for k,v in q.items() if isinstance(v,torch.Tensor)}
            memory,static_ms=measured(lambda:model.encode_static(**batch)); q=prep()
            def read(q): return model.read(memory,batch['node_mask'],text,textpad,**q)
            read(q) # warmup
            prep_times=[]; read_times=[]; dynamic_times=[]
            for _ in range(repeats):
                q,t=measured(prep); prep_times.append(t)
                out,t2=measured(lambda:read(q)); read_times.append(t2); dynamic_times.append(t+t2)
            path=Path(tmp)/f'{n}.json'; path.write_text(json.dumps(payload))
            _,_,cached_path=cached_encode(Path(tmp)/'cache',path,model,batch)
            _,hit,_=cached_encode(Path(tmp)/'cache',path,model,batch)
            row={'nodes':n,'edges':graph.edge_type.numel(),'synthetic':True,'parameters':model.num_parameters(),
                 'tokens':list(out['map_tokens'].shape),'tensorize_ms':round(tensor_ms,3),'static_ms':round(static_ms,3),
                 'prep_p50_ms':round(statistics.median(prep_times),3),'read_p50_ms':round(statistics.median(read_times),3),
                 'dynamic_p50_ms':round(statistics.median(dynamic_times),3),'dynamic_p95_ms':round(percentile(dynamic_times,.95),3),
                 'candidate_counts':{k:int(v.item()) for k,v in out.items() if k.endswith('_candidates')},
                 'cache_bytes':cached_path.stat().st_size,'cache_hit':hit,'peak_rss_mib_cumulative':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
                 'cuda_peak_mib':round(torch.cuda.max_memory_allocated(device)/1024**2,2) if device.type=='cuda' else None}
            rows.append(row); print(json.dumps(row),flush=True)
    return {'device':str(device),'torch':torch.__version__,'threads':torch.get_num_threads(),'repeats':repeats,'rows':rows,'limitations':['synthetic map and language features','RSS includes process and earlier buckets; not incremental memory','no retrieval labels or downstream navigation metrics','static cache-key hashing excluded from dynamic read latency']}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--sizes',nargs='+',type=int,default=[100,500,2000,10000]); p.add_argument('--repeats',type=int,default=10); p.add_argument('--device',default='cpu'); p.add_argument('--output',required=True); a=p.parse_args()
    if a.repeats<1 or min(a.sizes)<10: p.error('invalid sizes/repeats')
    Path(a.output).write_text(json.dumps(run(a.sizes,a.repeats,a.device),indent=2)+'\n')

if __name__=='__main__': main()
