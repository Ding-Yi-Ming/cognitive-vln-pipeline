"""Single-map traceable inference from a trained checkpoint, no VLN controller."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from .cache import cached_encode,file_identity
from .schema7 import load_schema7,tensorize,collate_maps,check_checkpoint_features
from .query import prepare_query,node_text,trace
from .model import IPHME
from .language import LanguageBackbone


class MapSession:
    """Load static graph and node language features once; query multiple poses/instructions."""
    def __init__(self,model,backbone,map_path,cache_dir,checkpoint_sha,device):
        if model.training or backbone.training: raise ValueError('inference requires eval mode')
        self.model,self.backbone,self.device=model,backbone,device
        self.graph=tensorize(load_schema7(map_path))
        self.batch={n:t.to(device) for n,t in collate_maps([self.graph]).items()}
        with torch.no_grad():
            labels=[node_text(r) for r in self.graph.records]
            node_text_emb=torch.cat([backbone.node_embeddings(labels[i:i+128]) for i in range(0,len(labels),128)])[None]
            self.memory,self.cache_hit,self.cache_path=cached_encode(cache_dir,map_path,model,self.batch,node_text=node_text_emb,text_backbone_sha=checkpoint_sha)

    def query(self,instruction,position,heading,*,floor=None,k=10):
        if self.model.training or self.backbone.training: raise ValueError('session requires eval mode')
        # Recreate the session if weights change. No reference-path data is accepted.
        q=prepare_query(self.graph,instruction,position,heading,floor=floor)
        q_t={n:t[None].to(self.device) for n,t in q.items() if isinstance(t,torch.Tensor)}
        with torch.no_grad():
            text,pad=self.backbone([instruction])
            out=self.model.read(self.memory,self.batch['node_mask'],text,pad,**q_t)
        info={'cache_hit':self.cache_hit,'cache_path':str(self.cache_path),'map_tokens_shape':list(out['map_tokens'].shape),
              'snap_error_m':q['snap_error_m'],'node_trace':trace(self.graph,out,k=k),
              'branch_gate':out['branch_gate'].cpu().tolist(),
              'fallbacks':{n:bool(t.item()) for n,t in out.items() if n.endswith('_fallback')},
              'candidates':{n:int(t.item()) for n,t in out.items() if n.endswith('_candidates')},
              'source':self.graph.source,'warning':'importance is model attribution, not verified navigation/visibility'}
        return out['map_tokens'].cpu(),info


def infer(model,backbone,map_path,cache_dir,checkpoint_sha,instruction,position,heading,device,*,floor=None,k=10):
    session=MapSession(model,backbone,map_path,cache_dir,checkpoint_sha,device)
    return session.query(instruction,position,heading,floor=floor,k=k)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--map',required=True); p.add_argument('--cache',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--weights',required=True); p.add_argument('--instruction',required=True); p.add_argument('--position',type=float,nargs=3,required=True); p.add_argument('--heading-rad',type=float,required=True)
    p.add_argument('--device',default='cpu'); p.add_argument('--output',required=True); args=p.parse_args()
    device=torch.device(args.device); state=torch.load(args.checkpoint,map_location=device,weights_only=True)
    check_checkpoint_features(state)
    backbone=LanguageBackbone(args.weights,unfreeze_top=0).to(device).eval(); backbone.load_state_dict(state['backbone'])
    model=IPHME(text_dim=backbone.dim,**state['config']['model']).to(device).eval(); model.load_state_dict(state['model'])
    tokens,report=infer(model,backbone,args.map,args.cache,file_identity(args.checkpoint),args.instruction,args.position,args.heading_rad,device)
    root=Path(args.output); root.mkdir(parents=True,exist_ok=False)
    torch.save(tokens,root/'map_tokens.pt'); (root/'trace.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
