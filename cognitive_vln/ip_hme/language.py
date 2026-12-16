"""Use the repository's pretrained MiniLM checkpoint via Hugging Face AutoModel.
No network download or randomly initialized fallback. Token dimension is retained.
"""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn


class LanguageBackbone(nn.Module):
    def __init__(self,weights,*,unfreeze_top=0,max_length=256):
        super().__init__()
        if not Path(weights).is_dir(): raise FileNotFoundError(weights)
        from transformers import AutoTokenizer,AutoModel
        self.tokenizer=AutoTokenizer.from_pretrained(str(weights),local_files_only=True)
        self.encoder=AutoModel.from_pretrained(str(weights),local_files_only=True)
        self.dim=int(self.encoder.config.hidden_size); self.max_length=max_length
        for p in self.encoder.parameters(): p.requires_grad_(False)
        if unfreeze_top not in (0,1,2): raise ValueError('only top 0–2 layers supported')
        if unfreeze_top:
            layers=self.encoder.encoder.layer  # MiniLM/BERT architecture, fail on incompatible backbone
            for layer in layers[-unfreeze_top:]:
                for p in layer.parameters(): p.requires_grad_(True)
        self.unfreeze_top=unfreeze_top

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        if mode and self.unfreeze_top:
            for layer in self.encoder.encoder.layer[-self.unfreeze_top:]: layer.train()
        return self

    def forward(self,texts):
        # No silent instruction truncation; split if a future dataset needs it.
        inputs=self.tokenizer(texts,padding=True,truncation=False,return_tensors='pt')
        if inputs['input_ids'].shape[1]>self.max_length:
            raise ValueError('instruction exceeds configured token length')
        inputs={k:v.to(next(self.encoder.parameters()).device) for k,v in inputs.items()}
        z=self.encoder(**inputs).last_hidden_state
        return z,~inputs['attention_mask'].bool()

    def node_embeddings(self,texts):
        z,pad=self(texts); valid=(~pad)[...,None]
        return z.masked_fill(~valid,0).sum(1)/valid.sum(1).clamp_min(1)
