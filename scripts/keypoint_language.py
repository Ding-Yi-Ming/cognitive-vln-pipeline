"""Encode verified navigation instructions with a fixed or trainable NeoBERT prefix."""

from collections import defaultdict

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from keypoint_plan import RoutePolicy, departure
from keypoint_wait import exit_if_paused


def split_encoder(path):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model, info = AutoModel.from_pretrained(
        path, local_files_only=True, trust_remote_code=True, output_loading_info=True)
    if (any(info[k] for k in ("missing_keys", "mismatched_keys", "error_msgs"))
            or set(info["unexpected_keys"]) - {"decoder.bias", "decoder.weight"}
            or len(model.transformer_encoder) != 28 or model.config.hidden_size != 768):
        raise ValueError(f"Unexpected NeoBERT: {info}")
    model.cuda().eval().requires_grad_(False)
    top = InstructionTop(model.transformer_encoder[-2:], model.layer_norm, model.freqs_cis)
    model.transformer_encoder = model.transformer_encoder[:-2]
    model.layer_norm = nn.Identity()
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Lower encoder was unfrozen")
    return tokenizer, model, top.requires_grad_(True)


class InstructionTop(nn.Module):
    def __init__(self, blocks, norm, freqs):
        super().__init__()
        self.blocks = blocks
        self.norm = norm
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, hidden, lengths):
        # Retain the two boundary tokens through both attention blocks. Only
        # the physical padding is masked; the navigation reader drops CLS/SEP.
        columns = torch.arange(hidden.size(1), device=hidden.device)
        mask = columns < lengths[:, None]
        freq = self.freqs[:hidden.size(1)].unsqueeze(0)
        with torch.autocast(hidden.device.type, enabled=False):
            for block in self.blocks:
                hidden, _ = block(hidden, mask[:, None, None, :], freq, False)
            words = self.norm(hidden)[:, 1:-1]
        keep = columns[:-2] < (lengths - 2)[:, None]
        return words.masked_fill(~keep[:, :, None], 0).bfloat16()


class InstructionBank:
    """Cache token IDs when training the prefix, otherwise cache its frozen output."""

    def __init__(self):
        self.rows = defaultdict(list)

    def lookup(self, scene, start):
        # Probe rewordings can share an ID with an original. Match the actual
        # input as well. The episode identifier is never fed to the network.
        for frozen, value in self.rows.get((scene, start.eid), ()):
            if frozen.dtype == start.words.dtype and torch.equal(frozen, start.words):
                return value
        raise ValueError(f"Unverified instruction {scene}/{start.eid}")

    def register(self, scene, eid, features, tokens, value):
        """Index the two actual caller inputs after validating the same sentence."""
        if tokens.dtype != torch.long or tokens.ndim != 1 or features.ndim != 2 or len(tokens) != len(features):
            raise ValueError(f"Unaligned instruction {scene}/{eid}")
        # R2R rollout supplies content IDs. Demonstrations, paraphrases and
        # RxR supply the encoder features. Both require an exact input match.
        self.rows[scene, eid].extend(((features, value), (tokens.clone(), value)))

    @torch.no_grad()
    def fill(self, out, rows, tokenizer, lower, top, *, tokens_only=False):
        states = {p.requires_grad for p in lower.parameters()}
        if len(states) != 1:
            raise ValueError("Ambiguous NeoBERT prefix training state")
        tokens_only = tokens_only or states.pop()
        rows = sorted(rows, key=lambda r: len(r[3]))
        worst = 0.
        for offset in range(0, len(rows), 64):
            exit_if_paused(out)
            batch = rows[offset:offset+64]
            inputs = tokenizer([v[2] for v in batch], padding=True, truncation=False,
                               return_tensors="pt", return_special_tokens_mask=True)
            lengths = inputs.attention_mask.sum(1)
            expected = torch.tensor([len(r[3])+2 for r in batch])
            cols = torch.arange(inputs.input_ids.size(1))
            mask = inputs.attention_mask.bool() & ~inputs.special_tokens_mask.bool()
            if (not torch.equal(expected, lengths) or lengths.max() > lower.config.max_length
                    or not torch.equal(mask, (cols > 0) & (cols < lengths[:, None]-1))):
                raise ValueError("Text tokenization differs from the original cache")
            x = lower(input_ids=inputs.input_ids.cuda(), attention_mask=inputs.attention_mask.cuda()).last_hidden_state
            words = top(x, lengths.cuda()).cpu()
            # Check actual alignment, allowing for FP32 attention recomputed
            # with another batch shape before the original BF16 rounding.
            old = pad_sequence([r[3] for r in batch], batch_first=True).float()
            diff = (words.float()-old).flatten(1).norm(dim=1) / old.flatten(1).norm(dim=1)
            if not torch.isfinite(diff).all() or diff.max() > .01:
                raise ValueError(f"NeoBERT split changed instruction features: {diff.max()}")
            worst = max(worst, float(diff.max()))
            # Keep the prefix on its original device. Keeping another copy of
            # all token states in host RAM can exhaust the worker's cgroup.
            hidden = inputs.input_ids.to(x.device) if tokens_only else x.detach()
            for i, (scene, eid, _, original) in enumerate(batch):
                size = int(lengths[i])
                self.register(scene, eid, original, inputs.input_ids[i, 1:size-1], hidden[i, :size].clone())
            if offset % 3200 == 0:
                print("NeoBERT", "tokens" if tokens_only else "frozen prefix", offset+len(batch), "/", len(rows), worst,
                      "device GiB", round(torch.cuda.memory_allocated()/2**30, 2), flush=True)
        return dict(inputs=len(rows), max_relative_error=worst)


def instruction_prefix(lower, ids, lengths):
    """Run all prefix layers, bounding backward memory for long RxR instructions."""
    attention = torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
    if not torch.is_grad_enabled() or ids.numel() <= 1024:
        # The backbone expands this mask over heads and query tokens. Keep
        # its original layout but avoid each layer converting int64 to bool.
        return lower(input_ids=ids, attention_mask=attention).last_hidden_state
    # Same single sequence mask and rotary input as InstructionTop.
    freq = lower.freqs_cis[:ids.size(1)].unsqueeze(0)
    hidden = lower.encoder(ids)
    blocks = lower.transformer_encoder

    def segment(x, start):
        for i in range(start, min(start+4, len(blocks))):
            x, _ = blocks[i](x, attention[:, None, None, :], freq, False)
        return x

    # Keep medium sequences on the 80 GiB training card. Recompute only the
    # longest batches, for which saving all activations is still expensive.
    for start in range(0, len(blocks), 4):
        if ids.numel() <= 4096:
            hidden = segment(hidden, start)
        else:
            hidden = checkpoint(segment, hidden, start, use_reentrant=False)
    return hidden


class FrozenPrefixCache:
    """Keep exact FP32 prefix outputs for repeated primary training batches."""

    def __init__(self, limit=10 * 2**30):
        self.limit = limit
        self.used = self.hits = self.misses = 0
        self.values = {}
        self.version = None

    def __call__(self, lower, ids, lengths):
        if torch.is_grad_enabled() or lower.training or any(p.requires_grad for p in lower.parameters()):
            raise ValueError("Only a frozen evaluation-mode text prefix can be cached")
        # Invalidate on load_state_dict, parameter replacement or buffer edits.
        version = tuple((id(x), x._version) for x in (*lower.parameters(), *lower.buffers()))
        if self.version != version:
            self.values.clear()
            self.used = 0
            self.version = version
        # Preserve padding and batch order as well as the words. The same ID
        # may have several texts and the exact GEMM shape matters for replay.
        key = (ids.device, ids.shape, torch.cat((ids, lengths[:, None]), 1).cpu().numpy().tobytes())
        if key in self.values:
            self.hits += 1
            return self.values[key]
        self.misses += 1
        value = instruction_prefix(lower, ids, lengths)
        size = value.untyped_storage().nbytes()
        if self.used + size <= self.limit:
            self.values[key] = value
            self.used += size
        return value


class LanguagePolicy(RoutePolicy):
    def frozen_inputs(self, encoded, starts):
        """Construct the immutable inputs for this batch."""
        m = encoded.memory
        here, distance, depth, _, mask, rotation = departure(
            m.index, starts, m.xyz.device, self.budget, include_words=False)
        prefix = [self.bank.lookup(m.scene, e) for e in starts]
        hidden = pad_sequence(prefix, batch_first=True).to(m.xyz.device, non_blocking=True)
        return here, distance, depth, hidden, mask, rotation

    def instruction_words(self, frozen, *, prefix_cache=None):
        _, _, _, hidden, mask, _ = frozen
        lengths = mask.sum(1)+2
        if hasattr(self, "lower"):
            if hidden.ndim != 2 or hidden.dtype != torch.long:
                raise ValueError("Full NeoBERT training requires token IDs, not cached embeddings")
            with torch.autocast(hidden.device.type, enabled=False):
                with torch.set_grad_enabled(torch.is_grad_enabled() and any(
                        p.requires_grad for p in self.lower.parameters())):
                    encode = instruction_prefix if prefix_cache is None else prefix_cache
                    hidden = encode(self.lower, hidden, lengths)
        return self.tail(hidden, lengths)

    def forward(self, encoded, starts, *, frozen=None, words=None):
        if not hasattr(self, "tail"):
            return super().forward(encoded, starts)
        if frozen is None:
            frozen = self.frozen_inputs(encoded, starts)
        here, distance, depth, _, mask, rotation = frozen
        if words is None:
            words = self.instruction_words(frozen)
        return self.read_departure(encoded.memory, (here, distance, depth, words, mask, rotation))
