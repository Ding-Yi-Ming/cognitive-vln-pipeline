"""Known-label-only auxiliary and policy losses."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def retrieval_loss(logits, positive, known):
    positive=positive.bool(); known=known.bool() & torch.isfinite(logits)
    if (positive & ~known).any(): raise ValueError('positive must be known and valid')
    valid=positive.any(1)
    if not valid.any(): return logits[torch.isfinite(logits)].sum()*0
    x=logits[valid]; k=known[valid]; p=positive[valid]
    # Multi-positive set likelihood; unknown nodes do not become negatives.
    return (torch.logsumexp(x.masked_fill(~k,-torch.inf),1)-torch.logsumexp(x.masked_fill(~p,-torch.inf),1)).mean()


def graph_loss(model,memory,pairs,labels):
    # labels == -1 denote unknown. Pairs must come from explicitly verified relations.
    valid=labels>=0
    if not valid.any(): return memory.sum()*0
    flat=memory.flatten(0,1); src,dst=pairs[:,valid]
    return F.cross_entropy(model.graph_head(torch.cat((flat[src],flat[dst]),-1)),labels[valid])


def navigation_loss(policy_logits,waypoint_label):
    valid=waypoint_label>=0
    if not valid.any(): return policy_logits[torch.isfinite(policy_logits)].sum()*0
    return F.cross_entropy(policy_logits[valid],waypoint_label[valid])


def alignment_loss(rgb,view,verified):
    verified=verified.bool()
    if verified.sum()<2: return rgb.sum()*0
    a=F.normalize(rgb[verified],dim=-1); b=F.normalize(view[verified],dim=-1)
    scores=a@b.T/.07; y=torch.arange(len(a),device=a.device)
    return (F.cross_entropy(scores,y)+F.cross_entropy(scores.T,y))/2


def distillation_loss(logits,teacher_probs,known):
    # A teacher's offline importance is not geometrical ground truth.
    known=known.bool() & torch.isfinite(logits)
    teacher=teacher_probs.masked_fill(~known,0)
    valid=teacher.sum(1)>0
    if not valid.any(): return logits[torch.isfinite(logits)].sum()*0
    t=teacher[valid]/teacher[valid].sum(1,keepdim=True)
    logp=F.log_softmax(logits[valid].masked_fill(~known[valid],-torch.inf),dim=-1).masked_fill(~known[valid],0)
    return -(t*logp).sum(1).mean()
