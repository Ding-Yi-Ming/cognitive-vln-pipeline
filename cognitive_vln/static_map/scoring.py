"""All comparisons use full FP32 significands, independently of encoder AMP."""

import os
from contextlib import contextmanager

import torch
from torch.nn import functional as F


def strict_matmul():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    return dict(
        matmul=torch.get_float32_matmul_precision(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
    )


def similarity(vectors, gallery):
    with torch.autocast(vectors.device.type, enabled=False):
        return (
            F.normalize(vectors.float(), dim=-1)
            @ F.normalize(gallery.float(), dim=-1).T
        )


def ranking(scores, positive, group=None, eps=1e-6):
    """Vectorized ragged ranking. MRR refers to the best positive's average tied rank."""
    scores, positive = scores.float().cpu(), positive.cpu().bool()
    if group is None:
        group = torch.arange(len(scores)).repeat_interleave(scores.shape[1])
    group = group.cpu()
    scores, positive = scores.flatten(), positive.flatten()
    if not len(scores) or not torch.isfinite(scores).all():
        raise ValueError("Empty or nonfinite ranking scores")
    n = int(group.max()) + 1

    def count(mask):
        return torch.zeros(n).index_add_(0, group, mask.float())

    def maximum(x):
        return x.new_full((n,), -torch.inf).scatter_reduce_(0, group, x, "amax")

    top, pos = maximum(scores), maximum(scores.masked_fill(~positive, -torch.inf))
    if not torch.isfinite(pos).all():
        raise ValueError("Candidate set is missing a positive")
    winners = scores == top[group]
    t, p = count(winners), count(winners & positive)
    higher, equal = count(scores > pos[group]), count(scores == pos[group])
    near = count((top[group] - scores <= eps) & ~winners)

    # Expected fraction of all positives recovered, averaging across ties at the cutoff.
    def recall(k):
        remaining = scores.clone()
        previous, found = torch.zeros(n), torch.zeros(n)
        for _ in range(k):
            level = maximum(remaining)
            same = (remaining == level[group]) & torch.isfinite(remaining)
            size = count(same)
            found += count(same & positive) * (
                (k - previous) / size.clamp_min(1)
            ).clamp(0, 1)
            previous += size
            remaining[same] = -torch.inf
        return found / count(positive)

    return dict(
        strict_top1=((p == 1) & (t == 1)).float(),
        expected_top1=p / t,
        top_set_hit=(p > 0).float(),
        tie_rate=(t > 1).float(),
        near_tie_rate=(near > 0).float(),
        mrr_avg_rank=(higher + (equal + 1) / 2).reciprocal(),
        recall_at_1=p / t / count(positive),
        recall_at_5=recall(5),
    )


@contextmanager
def reproducible_encoding():
    """Make duplicate CUDA scatter reductions repeatable during offline export.

    Enter before the first CUDA matmul. Restore the caller's settings even if
    an invalid map or a mismatched encoder aborts an export.
    """
    previous = torch.get_deterministic_debug_mode()
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        if workspace not in (":4096:8", ":16:8"):
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)
        if workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
