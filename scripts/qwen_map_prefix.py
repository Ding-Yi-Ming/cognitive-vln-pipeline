"""One causal Qwen3.5 sequence per episode, sharing the identical map prefix.

Transformers 5.3 only resumes its gated delta layers for one-token generation.
For multi-token training resume both the convolution and the recurrent state.
Use the model's own projections, rotary embeddings, kernels and decoder blocks.
The cache belongs to one encoded scene and must stay attached to autograd.
"""

from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class ActivationLimits(NamedTuple):
    map_rows: int
    sequence_tokens: int
    replicated_rows: int


def activation_limits(device):
    """Choose what to retain for backward within the training process's GPU budget.

    The map itself is shared. Full-attention K/V grows with map rows times
    batch size, while the instruction and action activations grow with the
    number of padded suffix tokens. Check both before retaining the suffix.
    """
    if device.type == "cuda":
        capacity = torch.cuda.get_device_properties(device).total_memory
        if capacity * torch.cuda.get_per_process_memory_fraction(device.index) >= 60 * 2**30:
            return ActivationLimits(11000, 12500, 130000)
    return ActivationLimits(4800, 8000, 80000)


def checkpoint_map(qwen, values):
    """Recompute large map layers with a fresh cache on each backward replay."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

    positions = torch.arange(values.size(1), device=values.device)
    rotary = qwen.rotary_emb(values, positions.view(1, 1, -1).expand(3, 1, -1))
    cache = Qwen3_5DynamicCache(config=qwen.config)

    def step(x, i, block):
        scratch = Qwen3_5DynamicCache(config=qwen.config)
        x = block(x, position_embeddings=rotary, past_key_values=scratch,
                  attention_mask=None, cache_position=positions)
        if block.layer_type == "full_attention":
            return x, scratch.key_cache[i], scratch.value_cache[i]
        return x, scratch.conv_states[i], scratch.recurrent_states[i]

    for i, block in enumerate(qwen.layers):
        values, a, b = checkpoint(step, values, i, block, use_reentrant=False)
        if block.layer_type == "full_attention":
            cache.key_cache[i], cache.value_cache[i] = a, b
        else:
            cache.conv_states[i], cache.recurrent_states[i] = a, b
    return qwen.norm(values), cache


class SharedKeys:
    def __init__(self, cache):
        self.cache = cache

    def update(self, key, value, layer_idx, cache_kwargs=None):
        def append(previous, current):
            return torch.cat((previous.expand(len(current), -1, -1, -1), current), dim=2)
        return (append(self.cache.key_cache[layer_idx], key),
                append(self.cache.value_cache[layer_idx], value))


def continue_delta(layer, x, cache):
    """Resume the official chunk recurrence independently for each instruction."""
    batch, length = x.shape[:2]
    i = layer.layer_idx
    raw = layer.in_proj_qkv(x).transpose(1, 2)
    # The cache holds kernel_size samples. The first new token needs K-1.
    history = cache.conv_states[i][:, :, 1:].expand(batch, -1, -1)
    conv = torch.cat((history, raw), -1)
    if layer.causal_conv1d_fn is None:
        mixed = F.silu(layer.conv1d(conv)[:, :, :conv.size(-1)])
    else:
        mixed = layer.causal_conv1d_fn(
            x=conv, weight=layer.conv1d.weight.squeeze(1), bias=layer.conv1d.bias,
            activation=layer.activation, seq_idx=None)
    q, k, v = mixed[:, :, -length:].transpose(1, 2).split(
        (layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
    repeat = layer.num_v_heads // layer.num_k_heads
    q = q.reshape(batch, length, -1, layer.head_k_dim).repeat_interleave(repeat, dim=2)
    k = k.reshape(batch, length, -1, layer.head_k_dim).repeat_interleave(repeat, dim=2)
    v = v.reshape(batch, length, -1, layer.head_v_dim)
    g = -layer.A_log.float().exp() * F.softplus(layer.in_proj_a(x).float() + layer.dt_bias)
    beta = layer.in_proj_b(x).sigmoid()
    initial = cache.recurrent_states[i].expand(batch, -1, -1, -1).contiguous()
    output, _ = layer.chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=initial, output_final_state=False,
        use_qk_l2norm_in_kernel=True)
    z = layer.in_proj_z(x).reshape(-1, layer.head_v_dim)
    mixed = layer.norm(output.reshape_as(z), z)
    return layer.out_proj(mixed.reshape(batch, length, -1))


def from_map(qwen, cache, x):
    """Equivalent to concatenating map, instruction and pose/action pairs.

    All sequences have right padding only. No other episode can write to
    the shared prefix. Outputs at padding positions are never consumed.
    """
    start = cache.get_seq_length()
    end = start + x.size(1)
    positions = torch.arange(start, end, device=x.device)
    rotary = qwen.rotary_emb(x, positions.view(1, 1, -1).expand(3, len(x), -1))
    allowed = torch.arange(end, device=x.device)[None, :] <= positions[:, None]
    shared = SharedKeys(cache)
    def step(x, block):
        if block.layer_type == "full_attention":
            return block(x, position_embeddings=rotary, attention_mask=allowed[None, None],
                         past_key_values=shared, cache_position=positions)
        if block.layer_type == "linear_attention":
            x = x + continue_delta(block.linear_attn, block.input_layernorm(x), cache)
            return x + block.mlp(block.post_attention_layernorm(x))
        raise ValueError(f"Unsupported Qwen layer {block.layer_type}")

    recompute = False
    if torch.is_grad_enabled():
        limits = activation_limits(x.device)
        recompute = (start + len(x) * x.size(1) > limits.sequence_tokens
                     or start * len(x) > limits.replicated_rows)
    for block in qwen.layers:
        if recompute:
            x = checkpoint(step, x, block, use_reentrant=False)
        else:
            x = step(x, block)
    return qwen.norm(x)
