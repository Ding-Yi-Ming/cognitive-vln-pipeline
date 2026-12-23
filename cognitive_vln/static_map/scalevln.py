"""Additional topology supervision from ScaleVLN training scenes only.

The HM3D meshes supply traversable geometry. No object labels, room names,
navigation trajectories, commands or rewards are inferred from these files.
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import read
from .data import DISCRETE, EDGE_FIELDS, FIELDS, KINDS, RELATIONS
from .dataset import file_version
from .evaluation import precision
from .map_index import build_index
from .model import region_features
from .passage import branch_loss
from .targets import distances, to_device, transitions
from .views import clean_view, inputs


def geometry(path, schema, dim):
    with np.load(path, allow_pickle=False) as data:
        xyz = torch.from_numpy(data["xyz"]).float()
        links = torch.from_numpy(data["links"]).long()
        owner = torch.from_numpy(data["owner"]).long()
        passage = torch.from_numpy(data["passage"]).long()
        area = torch.from_numpy(data["area"]).float()
    n, r = len(xyz), len(area)
    if (
        r < 3
        or r > 96
        or owner.shape != (n,)
        or owner.min() < 0
        or owner.max() >= r
        or links.min() < 0
        or links.max() >= n
        or area.min() <= 0
        or not torch.isfinite(area).all()
        or not torch.isfinite(xyz).all()
    ):
        raise ValueError(f"Invalid geometric regions in {path}")
    counts = torch.bincount(owner, minlength=r)
    crossed = owner[links].sort(1).values.unique(dim=0)
    if counts.min() < 1 or not torch.equal(
        crossed[crossed[:, 0] != crossed[:, 1]], passage
    ):
        raise ValueError("Each passage must have a verified physical crossing")
    centers = xyz.new_zeros(r, 3).index_add(0, owner, xyz) / counts[:, None]
    size = n + r
    x = xyz.new_zeros(size, len(FIELDS))
    x[:, :3] = torch.cat([xyz, centers])
    x[n:, FIELDS.index("area_m2")] = area
    valid = torch.zeros_like(x, dtype=torch.bool)
    valid[:, :3] = True
    valid[n:, FIELDS.index("area_m2")] = True
    kind = torch.full((size,), KINDS.index("geometry"), dtype=torch.long)
    kind[n:] = KINDS.index("region")
    membership = torch.stack([torch.arange(n), n + owner], 1)
    edge = torch.cat([links, links.flip(1), membership, n + passage]).T.contiguous()
    rel = torch.cat(
        [
            torch.full((count,), RELATIONS.index(name), dtype=torch.long)
            for name, count in (
                ("geometry", 2 * len(links)),
                ("membership", n),
                ("connected_passage", len(passage)),
            )
        ]
    )
    a, b = edge
    delta = x[b, :3] - x[a, :3]
    length = delta.norm(dim=1, keepdim=True)
    attrs = xyz.new_zeros(len(rel), len(EDGE_FIELDS))
    attrs[:, :7] = torch.cat([delta, length, delta / length.clamp_min(1e-8)], 1)
    ev = torch.zeros_like(attrs, dtype=torch.bool)
    ev[:, :4] = True
    ev[:, 4:7] = length > 0
    distinct, inverse = (a.minimum(b) * size + a.maximum(b)).unique(return_inverse=True)
    raw = dict(
        x=x,
        valid=valid,
        kind=kind,
        edge=edge,
        rel=rel,
        e=attrs,
        ev=ev,
        group=inverse,
        pairs=len(distinct),
        base_region=kind == KINDS.index("region"),
        inventory_known=torch.zeros(size, dtype=torch.bool),
        ids=list(range(size)),
        labels=[None] * size,
        attrs=[[None] * len(DISCRETE)] * size,
        origins=["recorded"] * n + ["member_centroid"] * r,
        decision_flags=torch.zeros(size, 2, dtype=torch.bool),
        decision_features=torch.empty(0, 6),
        decision_edges=torch.empty(2, 0, dtype=torch.long),
    )
    g = inputs(raw, schema, torch.zeros(size, dim))
    idx = build_index(g)
    rooms = idx["region_rows"].tolist()
    adjacent, _ = transitions(g, rooms)
    target = distances(adjacent, {v: i for i, v in enumerate(rooms)})
    if (target["bucket"] == 4).any():
        raise ValueError("Disconnected HM3D region graph")
    return g, idx, target


class ScaleTopology:
    def __init__(self, root, train):
        self.root = Path(root)
        manifest = read(self.root / "manifest.json")
        self.scenes = sorted(s for s, v in manifest["scenes"].items() if "regions" in v)
        excluded = {
            scene
            for split in read(train.root / "audit.json")["splits"].values()
            for scene in split
        }
        if (
            train.split != "train"
            or not self.scenes
            or manifest["annotation"] != "honglyhly/SimpleVLN_SFT_Data/SFT/ScaleVLN"
            or manifest["source"] != "honglyhly/SimpleVLN_SCENCE_DATA"
        ):
            raise ValueError("Expected verified ScaleVLN training graphs")
        for s in self.scenes:
            num, name = s.split("-")
            if (
                not num.isdigit()
                or not 0 <= int(num) < 800
                or not name.isalnum()
                or name in excluded
                or s in excluded
                or manifest["scenes"][s]["annotation_records"] < 1
            ):
                raise ValueError("Non-training or overlapping scene")
        self.schema = train.schema
        self.dim = train.meta["dimension"]
        self.contract = {
            "manifest": manifest,
            "versions": {s: file_version(self.root / f"{s}.npz") for s in self.scenes},
        }

    def loss(self, name, enc, head, cfg, device):
        g, idx, pairs = geometry(self.root / f"{name}.npz", self.schema, self.dim)
        view = clean_view(to_device(g, device))
        pairs = to_device(pairs, device)
        with precision(device, cfg["training"]["precision"]):
            mem = enc(view, to_device(idx, device))
            out = head.region_pair(
                region_features(mem.region_topology, pairs["pairs"])
            ).float()
        junction, count = branch_loss(mem.region_topology, pairs)
        hops = F.cross_entropy(out, pairs["bucket"])
        return cfg["loss_weights"]["region_pair"] * hops + cfg["training"][
            "branch_weight"
        ] * junction, int(count)

    def batches(self, steps, seed):
        scenes = self.scenes.copy()
        random.Random(seed).shuffle(scenes)
        return [scenes[i::steps] for i in range(steps)]
