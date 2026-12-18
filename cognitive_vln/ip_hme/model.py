"""IP-HME v1 adaptation of the supplied v0.1 prototype.

Static sparse typed attention; independent query phase; fair ablation conditions.
Node IDs are used only to trace outputs, not as network inputs.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from .schema7 import NODE_DIM, NODE_TYPES, EDGE_TYPES

MODES = ('static', 'instruction', 'position', 'joint', 'joint-no-global', 'joint-no-local')


# Size of one expanded edge tensor. Larger blocks trade memory for fewer launches.
_ATTENTION_BLOCK_BYTES = 128 << 20
_CHECKPOINT_BYTES = 16 << 20


class SparseRelationalLayer(nn.Module):
    def __init__(self, dim, edge_types, heads, dropout):
        super().__init__()
        if dim % heads: raise ValueError('dim must be divisible by heads')
        self.heads, self.width = heads, dim // heads
        self.q = nn.Linear(dim, dim); self.k = nn.Linear(dim, dim); self.v = nn.Linear(dim, dim)
        self.rel_k = nn.Embedding(edge_types, dim); self.rel_v = nn.Embedding(edge_types, dim)
        self.out = nn.Linear(dim, dim); self.norm1 = nn.LayerNorm(dim); self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*2, dim))
        self.dropout = nn.Dropout(dropout)

    def _attention(self, q, k, v, rel_k, rel_v, edges, types):
        # Heads are independent. Each block still normalizes over *all*
        # incoming edges of every destination, including parallel relations.
        src, dst = edges
        n, heads, width = q.shape
        keys = k[src] + F.embedding(types, rel_k).reshape(-1, heads, width)
        score = (q[dst] * keys).sum(-1).float() / width**.5
        index = dst[:, None].expand(-1, heads)
        maxima = score.new_full((n, heads), -torch.inf)
        maxima.scatter_reduce_(0, index, score.detach(), reduce='amax', include_self=True)
        exp = (score - maxima[dst]).exp()
        total = score.new_zeros(n, heads).scatter_add_(0, index, exp)
        values = v[src] + F.embedding(types, rel_v).reshape(-1, heads, width)
        weight = (exp / total[dst].clamp_min(1e-12)).to(values.dtype)
        return values.new_zeros(n, heads, width).index_add_(
            0, dst, weight[..., None] * values)

    def forward(self, x, edges, types):
        n, d = x.shape
        if not edges.numel():
            agg = torch.zeros_like(x)
        else:
            q, k, v = (proj(x).reshape(n, self.heads, self.width)
                       for proj in (self.q, self.k, self.v))
            # Bound the live edge expansion. Recompute only deterministic
            # attention, keeping the independent per-position dropout masks.
            per_head = types.numel() * self.width * x.element_size()
            block = max(1, _ATTENTION_BLOCK_BYTES // per_head)
            recompute = torch.is_grad_enabled() and per_head * self.heads >= _CHECKPOINT_BYTES
            parts = []
            for start in range(0, self.heads, block):
                end = min(start + block, self.heads)
                cols = slice(start * self.width, end * self.width)
                args = (q[:, start:end], k[:, start:end], v[:, start:end],
                        self.rel_k.weight[:, cols], self.rel_v.weight[:, cols], edges, types)
                if recompute:
                    part = checkpoint(self._attention, *args, use_reentrant=False,
                                      preserve_rng_state=False)
                else:
                    part = self._attention(*args)
                parts.append(part)
            agg = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)).reshape(n, d)
        x = self.norm1(x+self.dropout(self.out(agg)))
        return self.norm2(x+self.dropout(self.ffn(x)))


class QueryReader(nn.Module):
    def __init__(self, dim, count, heads, dropout):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1,count,dim)*.02)
        self.text_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.map_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim); self.norm2 = nn.LayerNorm(dim); self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim,dim*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(dim*2,dim))

    def forward(self, condition, memory, pad, candidates, text=None, text_pad=None):
        b, n, d = memory.shape
        mask = (~pad) & candidates
        empty = ~mask.any(1)
        # Explicit fall-back is traceable and never includes padding.
        mask = torch.where(empty[:,None], ~pad, mask)
        ids = [torch.where(row)[0] for row in mask]
        k = max(i.numel() for i in ids)
        indexes = torch.zeros(b,k,device=memory.device,dtype=torch.long)
        compact_pad = torch.ones(b,k,device=memory.device,dtype=torch.bool)
        for i,idx in enumerate(ids):
            indexes[i,:idx.numel()] = idx; compact_pad[i,:idx.numel()] = False
        mem = memory.gather(1,indexes[...,None].expand(-1,-1,d))
        q = self.query.expand(b,-1,-1)+condition[:,None,:]
        if text is not None:
            z,_ = self.text_attn(q,text,text,key_padding_mask=text_pad,need_weights=False)
            q = self.norm1(q+z)
        z,w = self.map_attn(q,mem,mem,key_padding_mask=compact_pad,need_weights=True,average_attn_weights=False)
        q = self.norm2(q+z); q = self.norm3(q+self.ffn(q))
        # Dense attribution is optional downstream storage, not dense map attention.
        w = w.mean(1).masked_fill(compact_pad[:,None,:],0)
        importance = memory.new_zeros(b,q.shape[1],n).scatter_add(2,indexes[:,None,:].expand(-1,q.shape[1],-1),w.to(memory.dtype))
        return q, importance, empty, (~compact_pad).sum(1)


class IPHME(nn.Module):
    def __init__(self, node_dim=NODE_DIM,text_dim=384,position_dim=16,dim=256,edge_types=len(EDGE_TYPES),heads=4,
                 dropout=.1,global_queries=8,task_queries=16,local_queries=24,mode='joint',learned_candidates=0,relative_geometry=False):
        super().__init__()
        if node_dim != NODE_DIM or edge_types != len(EDGE_TYPES): raise ValueError('incompatible navigation graph dimensions')
        if mode not in MODES: raise ValueError(mode)
        if min(global_queries,task_queries,local_queries) <= 0: raise ValueError('all base reader budgets must be positive')
        self.mode, self.dim, self.text_dim = mode, dim, text_dim
        if learned_candidates < 0: raise ValueError("negative candidate budget")
        self.learned_candidates = learned_candidates
        self.relative_geometry=relative_geometry
        if relative_geometry: self.relative_proj=nn.Sequential(nn.Linear(10,dim),nn.GELU(),nn.Linear(dim,dim),nn.LayerNorm(dim))
        self.total_queries = global_queries+task_queries+local_queries
        self.node_proj = nn.Sequential(nn.Linear(node_dim,dim),nn.LayerNorm(dim),nn.GELU())
        self.node_text_proj = nn.Linear(text_dim,dim,bias=False)
        self.type_embedding = nn.Embedding(len(NODE_TYPES),dim)
        self.graph_layers = nn.ModuleList([SparseRelationalLayer(dim,edge_types,heads,dropout) for _ in range(3)])
        self.text_proj = nn.Linear(text_dim,dim); self.text_norm = nn.LayerNorm(dim)
        self.position_encoder = nn.Sequential(nn.Linear(position_dim,dim),nn.GELU(),nn.Linear(dim,dim),nn.LayerNorm(dim))
        self.instruction_pool = nn.Sequential(nn.Linear(dim,dim),nn.Tanh())
        self.joint = nn.Sequential(nn.Linear(dim*3,dim*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(dim*2,dim),nn.LayerNorm(dim))
        counts = {'global':global_queries,'task':task_queries,'local':local_queries}
        if mode == 'joint-no-global': counts['task'] += counts.pop('global')
        if mode == 'joint-no-local': counts['task'] += counts.pop('local')
        self.readers = nn.ModuleDict({k:QueryReader(dim,v,heads,dropout) for k,v in counts.items()})
        self.branch_gate = nn.Sequential(nn.Linear(dim*3,dim),nn.GELU(),nn.Linear(dim,len(counts)))
        self.output_norm = nn.LayerNorm(dim)
        self.retrieval_query = nn.Linear(dim,dim,bias=False); self.retrieval_key = nn.Linear(dim,dim,bias=False)
        self.graph_head = nn.Sequential(nn.Linear(dim*2,dim),nn.GELU(),nn.Linear(dim,edge_types))

    def encode_static(self,node_features,node_types,node_mask,edge_index,edge_type,node_text=None):
        b,n,_ = node_features.shape
        pad = node_mask.bool()
        if pad.all(1).any(): raise ValueError('each map requires at least one valid node')
        if edge_index.shape != (2,edge_type.numel()): raise ValueError('edge shape mismatch')
        if edge_index.numel():
            src,dst = edge_index
            if (edge_index<0).any() or (edge_index>=b*n).any(): raise ValueError('out-of-range edge')
            if (src//n!=dst//n).any(): raise ValueError('cross-map edge')
            if pad.flatten()[edge_index].any(): raise ValueError('padding edge')
        x = self.node_proj(node_features)+self.type_embedding(node_types)
        if node_text is not None: x = x+self.node_text_proj(node_text)
        x = x.masked_fill(pad[...,None],0).reshape(b*n,self.dim)
        for layer in self.graph_layers: x = layer(x,edge_index,edge_type)
        return x.view(b,n,self.dim).masked_fill(pad[...,None],0)

    def read(self,memory,node_mask,instruction_tokens,instruction_mask,position_features,
             task_node_mask=None,local_node_mask=None,global_node_mask=None,relative_node_features=None):
        pad=node_mask.bool(); b,n,d=memory.shape
        if pad.all(1).any(): raise ValueError('empty map')
        use_i=self.mode not in ('static','position'); use_p=self.mode not in ('static','instruction')
        zero=memory.new_zeros(b,d); text=None; text_pad=None
        inst=zero; pos=zero
        if use_i:
            text_pad=instruction_mask.bool()
            if text_pad.all(1).any(): raise ValueError('instruction contains no valid tokens')
            text=self.text_norm(self.text_proj(instruction_tokens))
            valid=(~text_pad)[...,None]
            inst=self.instruction_pool(text.masked_fill(~valid,0).sum(1)/valid.sum(1))
        if use_p: pos=self.position_encoder(position_features)
        static=memory
        if use_p and self.relative_geometry:
            if relative_node_features is None or relative_node_features.shape!=(b,n,10): raise ValueError('relative node geometry required')
            memory=(memory+self.relative_proj(relative_node_features)).masked_fill(pad[...,None],0)
        joint=self.joint(torch.cat((inst,pos,inst*pos),-1)) if use_i or use_p else zero
        full=torch.ones_like(pad)
        masks={'global': global_node_mask if global_node_mask is not None else full,
               'task': task_node_mask if use_i and task_node_mask is not None else full,
               'local':local_node_mask if use_p and local_node_mask is not None else full}
        if self.learned_candidates and use_i:
            # Additional learned global semantic candidates; no ground-truth injection.
            allowed=(~pad) & (global_node_mask.bool() if global_node_mask is not None else full) & ~masks['task'].bool()
            scores=(self.retrieval_key(memory)*self.retrieval_query(joint)[:,None,:]).sum(-1)/d**.5
            ids=scores.detach().masked_fill(~allowed,-torch.inf).topk(min(n,self.learned_candidates),dim=1).indices
            extra=torch.zeros_like(pad).scatter(1,ids,allowed.gather(1,ids))
            masks['task']=masks['task'].bool() | extra
        conditions={'global':joint,'task':joint,'local':joint}
        zs=[]; imp=[]; result={}
        for name,reader in self.readers.items():
            z,w,fallback,count=reader(conditions[name],memory,pad,masks[name].bool(),text,text_pad)
            zs.append(z); imp.append(w)
            result.update({name+'_tokens':z,name+'_importance':w,name+'_fallback':fallback,name+'_candidates':count})
        gate=torch.softmax(self.branch_gate(torch.cat((inst,pos,joint),-1)),-1)
        fused=(torch.stack([z.mean(1) for z in zs],1)*gate[...,None]).sum(1)
        # A learnable full-graph score enables supervision even if heuristic candidates miss a target.
        # Static mode uses a constant learned query bias from the gate-compatible reader summary.
        if not (self.learned_candidates and use_i):
            rq = joint if use_i or use_p else fused
            scores=(self.retrieval_key(memory)*self.retrieval_query(rq)[:,None,:]).sum(-1)/d**.5
        scores=scores.masked_fill(pad,-torch.inf)
        result.update(map_tokens=self.output_norm(torch.cat(zs,1)+fused[:,None,:]),branch_gate=gate,
                      node_importance=(torch.stack([w.mean(1) for w in imp],1)*gate[...,None]).sum(1),
                      retrieval_logits=scores,static_node_features=static,conditioned_node_features=memory,condition=joint)
        return result

    def forward(self,node_features,node_types,node_mask,edge_index,edge_type,instruction_tokens,instruction_mask,
                position_features,task_node_mask=None,local_node_mask=None,global_node_mask=None,node_text=None,relative_node_features=None):
        memory=self.encode_static(node_features,node_types,node_mask,edge_index,edge_type,node_text)
        return self.read(memory,node_mask,instruction_tokens,instruction_mask,position_features,
                         task_node_mask,local_node_mask,global_node_mask,relative_node_features)

    def num_parameters(self): return sum(p.numel() for p in self.parameters())
