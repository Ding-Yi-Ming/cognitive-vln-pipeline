"""Sample semantic node descriptions independently of language, labels and policy draws."""

from dataclasses import dataclass
import random

import torch

from cognitive_vln.static_map.data import KINDS


# One draw per shared-map batch. Never use a target, trajectory or instruction
# to decide which nodes to leave visible: that would reveal the answer.
SINGLE_RATES = {"region": [.40, .95], "object": [.10, .40]}
MIXED_RATES = {"region": [.20, .80], "object": [.05, .35]}


def protocol(steps):
    return dict(input="node descriptions before graph encoding", unit="demonstration batch",
                seed="map-text/{seed}", single_steps=steps // 3, full_probability=1 / 3,
                single_region_given_mask=.75, single_rates=SINGLE_RATES, mixed_rates=MIXED_RATES,
                keep_per_type=1, online=False, calibration=False, evaluation=False)


@dataclass(frozen=True)
class TextMask:
    scene: str
    stage: str
    regions: tuple
    objects: tuple

    @property
    def mode(self):
        if self.regions:
            return "mixed" if self.objects else "region"
        return "object" if self.objects else "full"

    def apply(self, base):
        if base.scene != self.scene:
            raise ValueError("Mask and training graph disagree")
        indices = self.regions + self.objects
        if not indices:
            return base.descriptions
        rows = torch.tensor(indices, dtype=torch.long, device=base.descriptions.device)
        return base.descriptions.index_fill(0, rows, 0)


class DescriptionSampler:
    def __init__(self, memories, steps):
        self.steps = steps
        self.cfg = protocol(steps)
        self.pools = {}
        for scene, base in memories.items():
            kinds = base.kind.tolist()
            self.pools[scene] = {
                tag: tuple(i for i, k in enumerate(kinds) if k == KINDS.index(tag))
                for tag in SINGLE_RATES
            }

    def draw(self, scene, seed, step):
        if not 1 <= step <= self.steps:
            raise ValueError("Missing masking schedule position")
        pool = self.pools[scene]
        rng = random.Random(f"map-text/{seed}")
        single = step <= self.cfg["single_steps"]
        stage = "single" if single else "mixed"
        if rng.random() < self.cfg["full_probability"]:
            return TextMask(scene, stage, (), ())
        if single:
            tag = "region" if rng.random() < self.cfg["single_region_given_mask"] else "object"
            rates = {tag: SINGLE_RATES[tag]}
        else:
            rates = MIXED_RATES

        def sample(tag):
            rows = pool[tag]
            if tag not in rates or len(rows) < 2:
                return ()
            count = round(len(rows) * rng.uniform(*rates[tag]))
            count = max(1, min(count, len(rows) - self.cfg["keep_per_type"]))
            return tuple(rng.sample(rows, count))

        return TextMask(scene, stage, sample("region"), sample("object"))


def check_descriptions(base, view, mask=None):
    """Independently reconstruct the expected change on actual audited batches."""
    if view.index is not base.index or view.rows is not base.rows:
        raise ValueError("Training graph changed")
    hidden = torch.zeros_like(base.kind, dtype=torch.bool)
    record = dict(mode="full" if mask is None else mask.mode)
    for tag in SINGLE_RATES:
        kinds = base.kind == KINDS.index(tag)
        rows = () if mask is None else getattr(mask, tag + "s")
        count = int(kinds.sum())
        if rows:
            if (len(rows) >= count or len(set(rows)) != len(rows) or min(rows) < 0
                    or not bool(kinds[list(rows)].all())):
                raise ValueError("Invalid semantic node selection")
            hidden[list(rows)] = True
        record[tag] = dict(total=count, rows=list(rows))
    expected = base.descriptions.masked_fill(hidden[:, None], 0)
    if not torch.equal(view.descriptions, expected):
        raise ValueError("Unexpected description changes")
    if mask is not None:
        record["stage"] = mask.stage
    return record
