"""Replay repeated full-map training batches with fresh inputs and gradients."""

import torch

from keypoint_plan import departure
from keypoint_plan_train import METRICS
from rxr_scratch_batches import BATCH


def padded_shapes(batch, *, words, slots, choices):
    """Capacity limits select execution mode only. Longer inputs stay exact."""
    here, distance, depth, tokens, mask, rotation, labels, eligible, sites = batch
    if (tokens.size(1) > words or labels.size(1) > slots
            or max(eligible.size(2), sites.size(1)) > choices):
        return None
    n = len(here)
    return (here.shape, distance.shape, depth.shape, (n, words, tokens.size(-1)),
            (n, words), rotation.shape, (n, slots), (n, slots, choices), (n, choices))


def fill(buffers, batch):
    for i, (dest, src) in enumerate(zip(buffers, batch, strict=True)):
        if dest.shape == src.shape:
            dest.copy_(src)
        else:
            # Zero words with a false attention mask, -1 for all padded labels.
            dest.fill_(-1 if i >= 6 else 0)
            dest[tuple(slice(0, n) for n in src.shape)].copy_(src)


class RouteGraphs:
    """One trainer owns the cache. No parameters, labels or gradients are frozen."""

    def __init__(self, net, maps):
        self.net, self.maps = net, maps
        # The trajectory critic runs only on eager, sampled batches.
        self.parameters = tuple(p for name, p in net.named_parameters()
                                if p.requires_grad and not name.startswith("critic.")) + tuple(
                                    p for p in maps.parameters() if p.requires_grad)
        self.gradients = [torch.empty_like(p) for p in self.parameters]
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.graphs = {}
        self.hits = 0

    def capture(self, base, buffers):
        # The graph's only persistent outputs live outside the shared scratch
        # pool. Each replay consumes a complete forward and backward in order.
        metrics = base.xyz.new_empty(METRICS.index("text"), dtype=torch.float32)
        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            graph.capture_begin(pool=self.pool)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    state = self.net.read_departure(self.maps(base), buffers[:6])
                    loss, stats, _ = self.net.objective(state, *buffers[6:])
                computed = torch.autograd.grad(loss, self.parameters)
                torch._foreach_copy_(self.gradients, computed)
                metrics.copy_(stats)
            finally:
                graph.capture_end()
        current.wait_stream(self.stream)
        return graph, metrics

    def run(self, base, starts, targets, choices, sites, pairs):
        # Large maps already saturate the device. Avoid paying for extra
        # attention over padded instructions on those maps.
        if len(starts) != BATCH or len(base.ids) > 4096:
            return None
        words = max(len(e.words) for e in starts)
        capacity = 96 if words <= 96 else 320
        if words > capacity:
            return None
        batch = (*departure(base.index, starts, base.xyz.device, self.net.budget),
                 targets, choices, sites)
        shapes = padded_shapes(batch, words=capacity, slots=16, choices=256)
        if shapes is None:
            return None
        if pairs.shape != (len(starts), len(starts)) or pairs.dtype != torch.bool:
            raise ValueError("Missing same-route mask for CUDA replay")
        batch = (*batch, pairs)
        shapes = (*shapes, pairs.shape)
        key = (base.scene, capacity)
        if key not in self.graphs:
            # Cache the unchanging raw topology outside the capture. Learned
            # features and both sources of randomness are inside the graph.
            self.maps.model.structure(base)
            buffers = tuple(t.new_empty(s) for t, s in zip(batch, shapes, strict=True))
            fill(buffers, batch)
            graph, metrics = self.capture(base, buffers)
            self.graphs[key] = base, buffers, graph, metrics
        else:
            original, buffers, graph, metrics = self.graphs[key]
            if original is not base:
                raise ValueError("Map changed during capture")
            fill(buffers, batch)
        graph.replay()
        for p, g in zip(self.parameters, self.gradients, strict=True):
            p.grad = g
        self.hits += 1
        return metrics
