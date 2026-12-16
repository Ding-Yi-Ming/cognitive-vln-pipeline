"""Eval-only static cache. File versions use metadata, not full-file hashing."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import torch
from .schema7 import FEATURE_VERSION


def file_identity(path):
    p=Path(path).resolve(strict=True); st=p.stat()
    return {'path':str(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns,
            'ctime_ns':st.st_ctime_ns,'device':st.st_dev,'inode':st.st_ino}


def encoder_sha(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        if not key.startswith(('node_proj.','node_text_proj.','type_embedding.','graph_layers.')): continue
        t=value.detach().cpu().contiguous()
        h.update(json.dumps([key,str(t.dtype),list(t.shape)]).encode()); h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def static_cache_key(map_path,model,*,text_backbone_sha=None):
    return {'map_identity':file_identity(map_path),'feature_version':FEATURE_VERSION,
            'encoder_sha256':encoder_sha(model),'text_backbone_sha256':text_backbone_sha}


def cached_encode(cache_dir,map_path,model,batch,*,node_text=None,text_backbone_sha=None):
    if model.training: raise ValueError('static cache is eval only; never reuse stale activations during training')
    if batch['node_features'].shape[0]!=1: raise ValueError('cache requires one frozen map')
    if node_text is not None and not text_backbone_sha: raise ValueError('node text requires backbone identity')
    if node_text is None and text_backbone_sha is not None: raise ValueError('text identity without node text')
    key=static_cache_key(map_path,model,text_backbone_sha=text_backbone_sha)
    # Include actual node text bytes and tensorized input to avoid silently accepting a wrong batch.
    h=hashlib.sha256()
    for name,t in sorted(batch.items()):
        t=t.detach().cpu().contiguous(); h.update(json.dumps([name,str(t.dtype),list(t.shape)]).encode()); h.update(t.view(torch.uint8).numpy().tobytes())
    if node_text is not None:
        t=node_text.detach().cpu().contiguous(); h.update(json.dumps([str(t.dtype),list(t.shape)]).encode()); h.update(t.view(torch.uint8).numpy().tobytes())
    key['input_sha256']=h.hexdigest()
    root=Path(cache_dir); root.mkdir(parents=True,exist_ok=True)
    path=root/(hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()+'.pt')
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=True)
        if obj.get('key')!=key: raise ValueError('cache key mismatch')
        memory=obj['memory']; expected=(*batch['node_mask'].shape,model.dim)
        if tuple(memory.shape)!=expected or not torch.isfinite(memory).all(): raise ValueError('invalid cached tensor')
        return memory.to(batch['node_features'].device),True,path
    with torch.no_grad(): memory=model.encode_static(**batch,node_text=node_text)
    fd,tmp=tempfile.mkstemp(dir=root,suffix='.tmp'); os.close(fd)
    try:
        torch.save({'key':key,'memory':memory.detach().cpu()},tmp); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return memory,False,path
