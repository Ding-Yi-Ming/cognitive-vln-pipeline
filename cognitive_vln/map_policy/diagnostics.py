"""First-decision diagnostics on aligned unseen traces, excluded from selection."""

from collections import defaultdict

import numpy as np
import torch

from .dataset import Segment, collate
from .targets import route_targets


@torch.inference_mode()
def starts(net, data, threshold):
    if net.training or data.split != "val_unseen":
        raise ValueError("Only evaluate held-out starts after the rollout")
    totals = []
    for scene, segs in data.segments.items():
        memory = data.memories[scene]
        by_id = defaultdict(list)
        for s in segs:
            by_id[s.eid].append(s)
        rows = []
        for parts in by_id.values():
            s = parts[0]
            if s.samples[0]["t"]:
                raise ValueError("Missing start")
            events = parts[-1].events
            ref, _ = route_targets(
                [u for _, u in events], np.cumsum([x[6] for x, _ in events])
            )
            rows.append(
                (Segment(scene, s.eid, s.words, s.events[:1], s.samples[:1]), ref)
            )
        for offset in range(0, len(rows), 32):
            segments, targets = zip(*rows[offset : offset + 32])
            batch = collate(segments).to(memory.xyz.device)
            out = net(memory, batch.inputs)
            plan = out.diagnostics
            logp = plan["path_logp"]
            xyz = memory.xyz
            ref = xyz[memory.centers.new_tensor(targets)]
            delta = (xyz[plan["paths"]] - ref[:, None]).norm(dim=-1)
            # Spatial proxies on aligned graph nodes, never formal success.
            eligible = logp.isfinite()
            covered = (delta.mean(-1) < 1.5) & (delta[:, :, -1] < 3.0) & eligible
            ranked = covered.gather(1, logp.topk(min(logp.size(1), 5), 1).indices)
            positive = batch.targets["positive"]
            if positive.size(1):
                chosen = positive.gather(
                    1, out.move_logits.argmax(1, keepdim=True)
                ).squeeze(1)
            else:
                chosen = positive.any(1)
            go = out.stop_logit.sigmoid() < threshold
            totals.append(
                torch.stack(
                    [
                        torch.ones_like(go),
                        covered[:, : len(memory.centers)].any(1),
                        covered.any(1),
                        ranked[:, 0],
                        ranked.any(1),
                        positive.any(1),
                        chosen & go,
                        ranked[:, 0] & chosen & go,
                        ~go,
                    ],
                    1,
                ).sum(0)
            )
    result = torch.stack(totals).sum(0).tolist()
    if result[0] != data.aligned:
        raise ValueError("Unseen diagnostic coverage mismatch")
    return dict(
        zip(
            (
                "aligned",
                "direct_covered",
                "covered",
                "top1",
                "top5",
                "first_labeled",
                "first_correct",
                "top1_and_first",
                "stop",
            ),
            result,
        )
    )
