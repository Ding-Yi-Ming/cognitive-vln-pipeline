"""Frozen NeoBERT command weights with trainable directed-route projections.

The text computation follows chandar-lab/NeoBERT (2025, MIT). The local
implementation uses native PyTorch SwiGLU and SDPA with its published weights.
The map inputs, shared route position and asymmetric attention are specific to
this navigation policy. Route rows have no teacher-forced waypoints.
"""

from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..static_map.text import CHECKPOINTS
from .proposals import path_geometry
from .targets import ROUTE_POINTS


@lru_cache(maxsize=1)
def tokenizer(folder):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    if [tok.token_to_id(k) for k in ("[PAD]", "[UNK]", "[CLS]", "[SEP]")] != [
        0,
        100,
        101,
        102,
    ]:
        raise ValueError("Unexpected command vocabulary")
    return tok


def command_ids(c, text):
    ids = tokenizer(c["data"]["text_root"]).encode(text, add_special_tokens=False).ids
    if not ids or len(ids) + 2 > 4096 or any(i in (0, 100, 101, 102) for i in ids):
        raise ValueError("Invalid tokens in navigation instruction")
    return torch.tensor(ids, dtype=torch.long)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.w12 = nn.Linear(width, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        gate, value = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(gate) * value)


def rotate(x, phase):
    pairs = x.float().unflatten(-1, (-1, 2)).contiguous()
    values = torch.view_as_complex(pairs) * phase[None, :, None, :]
    return torch.view_as_real(values).flatten(-2).to(x.dtype)


class EncoderLayer(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.wo = nn.Linear(width, width, bias=False)
        self.ffn = SwiGLU(width, hidden)
        self.attention_norm = nn.RMSNorm(width, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)

    def forward(self, x, allowed, phase):
        # The pretrained projection interleaves Q/K/V within each head.
        q, k, v = (
            self.qkv(self.attention_norm(x))
            .unflatten(-1, (self.heads, -1))
            .chunk(3, -1)
        )
        result = F.scaled_dot_product_attention(
            rotate(q, phase).transpose(1, 2),
            rotate(k, phase).transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=allowed,
        )
        x = x + self.wo(result.transpose(1, 2).flatten(2))
        return x + self.ffn(self.ffn_norm(x))


def apply_layer(layer, x, allowed, phase):
    if layer.training and torch.is_grad_enabled() and x.requires_grad:
        return checkpoint(
            layer, x, allowed, phase, use_reentrant=False, preserve_rng_state=False
        )
    return layer(x, allowed, phase)


class RouteLanguage(nn.Module):
    """Read the command and compare reachable paths once per episode."""

    def __init__(self, model, cfg):
        super().__init__()
        width = model["text_dim"]
        heads = cfg["heads"]
        dim = width // heads
        self.join = cfg["join"]
        self.encoder = nn.Embedding(cfg["vocab"], width, padding_idx=0)
        self.transformer_encoder = nn.ModuleList(
            EncoderLayer(width, heads, cfg["hidden"]) for _ in range(cfg["layers"])
        )
        self.layer_norm = nn.RMSNorm(width, eps=1e-5)
        angle = torch.outer(
            torch.arange(4096).float(),
            10000 ** (-torch.arange(0, dim, 2).float() / dim),
        )
        self.register_buffer(
            "phase", torch.polar(torch.ones_like(angle), angle), persistent=False
        )
        self.point_norm = nn.LayerNorm(model["hidden_dim"])
        self.route_input = nn.Sequential(
            nn.Linear(ROUTE_POINTS * (model["hidden_dim"] + 9), width),
            nn.LayerNorm(width),
        )
        nn.init.constant_(self.route_input[1].weight, 0.1)
        self.route_output = nn.Linear(width, model["action_dim"], bias=False)
        # Gradients through the joint layers must still reach the map and
        # route projections. Freeze weights without detaching their inputs.
        for name, param in self.named_parameters():
            param.requires_grad_(self.new_projection(name))

    def initialize(self, folder):
        from safetensors import safe_open

        folder = Path(folder)
        repo, revision = CHECKPOINTS["neobert"]
        for f in ("model.safetensors", "tokenizer.json", "config.json"):
            meta = folder / ".cache/huggingface/download" / (f + ".metadata")
            if meta.read_text().splitlines()[0] != revision:
                raise ValueError("Command weight and tokenizer revision mismatch")
        with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as f:
            weights = {
                k.removeprefix("model."): f.get_tensor(k)
                for k in list(f.keys())
                if k.startswith("model.")
            }
            expected = {k for k in self.state_dict() if not self.new_projection(k)}
            if set(weights) != expected:
                raise ValueError("Unexpected pretrained command parameter names")
            with torch.no_grad():
                for name, source in weights.items():
                    dest = self.get_parameter(name)
                    if dest.shape != source.shape:
                        raise ValueError(name)
                    dest.copy_(source)
        return {"repo": repo, "revision": revision, "tensors": len(weights)}

    @staticmethod
    def new_projection(name):
        return name.startswith(("route_input.", "point_norm.", "route_output."))

    def route_tokens(self, m, start, rotation):
        paths = m.paths[start]
        lengths = m.travel[start].float()
        with torch.autocast(start.device.type, enabled=False):
            features = path_geometry(
                m.xyz[paths].float(), m.xyz[start].float(), rotation.float(), lengths
            )
        nodes = self.point_norm(m.local[paths])
        # Concatenate four ordered samples along each executable route, never
        # across candidate routes. Their order in the table is arbitrary.
        tokens = self.route_input(torch.cat((nodes, features), -1).flatten(2))
        return tokens, lengths.isfinite()

    def forward(self, ids, mask, routes, reachable):
        tokens = F.pad(ids, (1, 1))
        tokens[:, 0] = 101
        tokens.scatter_(1, mask.long().sum(1, keepdim=True) + 1, 102)
        text = tokens.ne(0)
        x = self.encoder(tokens)
        size = x.size(1)
        allowed = text[:, None, None]
        phase = self.phase[:size]
        for i, layer in enumerate(self.transformer_encoder):
            if i == self.join:
                # Text cannot see arbitrary graph ordering. Every route can
                # compare itself to the instruction and all reachable peers.
                x = torch.cat((x, routes), 1)
                allowed = (
                    torch.cat((text, reachable), 1)[:, None, None]
                    .expand(-1, 1, x.size(1), -1)
                    .clone()
                )
                allowed[:, :, :size, size:] = False
                phase = torch.cat((phase, self.phase[:1].expand(routes.size(1), -1)), 0)
            x = apply_layer(layer, x, allowed, phase)
        x = self.layer_norm(x)
        delta = self.route_output(x[:, size:]).masked_fill(~reachable[..., None], 0)
        return x[:, 1 : size - 1].masked_fill(~mask[..., None], 0), delta
