from dataclasses import dataclass, field

import torch
from torch import Tensor

from .config import MEMORY, identity
from .data import KINDS


def means(slots, owners, count):
    out = slots.float().new_zeros((count, slots.size(1))).index_add(0, owners, slots.float())
    sizes = owners.new_zeros(count).index_add(0, owners, torch.ones_like(owners))
    return out / sizes[:, None]


@dataclass
class EncoderMemory:
    node_embeddings: Tensor
    region_tokens: Tensor
    region_token_owner: Tensor
    region_rows: Tensor
    global_tokens: Tensor
    global_valid: bool
    debug: dict = field(default_factory=dict)

    @property
    def region_node_index(self):
        return self.region_rows[self.region_token_owner]


def export_memory(memory, raw, cfg, checkpoint, map_version):
    a = cfg['settings']['architecture']
    d = a['memory_dim']
    g = a['global']
    n = len(raw['ids'])
    z, r, glob = [
        x.detach().cpu().float()
        for x in (memory.node_embeddings, memory.region_tokens, memory.global_tokens)
    ]
    rows, owner = memory.region_rows.cpu(), memory.region_token_owner.cpu()
    actual = raw['kind'] == KINDS.index('region')
    if (
        not n
        or len(set(raw['ids'])) != n
        or z.shape != (n, d)
        or r.shape != (len(owner), d)
        or glob.shape != (g['num_tokens'] if g['enabled'] else 0, d)
        or memory.global_valid != g['enabled']
        or not torch.equal(rows, actual.nonzero().flatten())
        or owner.ndim != 1
        or owner.dtype != torch.long
        or (owner < 0).any()
        or (owner >= len(rows)).any()
        or len(owner.unique()) != len(rows)
        or not all(torch.isfinite(x).all() for x in (z, r, glob))
        or not torch.allclose(z[rows], means(r, owner, len(rows)), atol=1e-5, rtol=1e-5)
    ):
        raise ValueError('Invalid H3 output or region owners')
    return dict(
        format_version=MEMORY,
        node_ids=raw['ids'],
        embeddings=z,
        local_node_index=(~actual).nonzero().flatten(),
        region_rows=rows,
        region_tokens=r,
        region_token_owner=owner,
        region_node_index=rows[owner],
        global_tokens=glob,
        global_valid=memory.global_valid,
        coordinates=raw['x'][:, :3].clone(),
        coordinate_valid=raw['valid'][:, :3].clone(),
        node_kind=raw['kind'],
        edge_references=dict(
            edge_index=raw['edge'], relation=raw['rel'], features=raw['e'], valid=raw['ev']
        ),
        metadata=dict(
            architecture=a['name'],
            hidden_dim=a['hidden_dim'],
            memory_dim=d,
            checkpoint=checkpoint,
            map=map_version,
            config_id=identity(cfg['settings']),
            schema_id=identity(cfg['schema']),
            text_contract_id=identity(cfg['text']),
            geometry_frame='Habitat Y up, metres',
            storage_dtype='float32',
            local='all non-region rows including portals',
        ),
    )
