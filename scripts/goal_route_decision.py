"""Fuse the grounded instruction and confirmed graph arrivals inside Qwen's final blocks."""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from goal_route_qwen import QwenRoutePolicy, ridge
from keypoint_ordered import poses
from keypoint_wait import exit_if_paused
from keypoint_yaw import body_in_map


def pack_decision(words, mask, history, count, query):
    """Right pad after the action query, never between the words and route."""
    batch, width, _ = words.shape
    if mask.shape != (batch, width) or query.shape != words[:, 0].shape:
        raise ValueError("Grounded command shape mismatch")
    n = mask.sum(-1)
    # History always starts with the departure pose.
    end = n + 1 + count
    slots = torch.arange(width + history.size(1) + 1, device=words.device)[None]
    source = torch.cat((words, history, query[:, None]), 1)
    ix = torch.where(slots < n[:, None], slots, width + slots - n[:, None])
    ix = torch.where(slots >= end[:, None], source.size(1) - 1, ix)
    gathered = source.gather(1, ix[..., None].expand(-1, -1, words.size(-1)))
    valid = slots <= end[:, None]
    return gathered.masked_fill(~valid[..., None], 0), valid, end


class DecisionProjection(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden, bias=False))
        self.output = nn.Linear(hidden, width)

    def read(self, tail, language, mask, grounded, history, count, query):
        # One grounded vector for each original word, followed by ordered arrivals
        # and a final action slot. The slot has no access to any future action.
        scale = (language.float().square().mean(-1) * mask).sum(-1) / mask.sum(-1)
        scale = scale.clamp_min(1.e-8).sqrt().to(language.dtype)[:, None, None]
        inputs = self.context(torch.cat((grounded, history, query[:, None]), 1)) * scale
        text, past, slot = inputs.split([grounded.size(1), history.size(1), 1], dim=1)
        x, valid, end = pack_decision(language + text, mask, past, count, slot[:, 0])
        hidden = tail(inputs_embeds=x, attention_mask=valid, use_cache=False).last_hidden_state
        return hidden[torch.arange(len(end), device=x.device), end]


class QwenDecisionPolicy(QwenRoutePolicy):
    """The navigation heads receive the last action token at each simulated arrival."""

    def enable_decision(self):
        if hasattr(self, "core") or len(self.lower.layers) != 22 or len(self.tail.layers) != 2:
            raise ValueError("Expected a two-block encoder checkpoint")
        # Preserve the original layer objects and indices, including rotary attention.
        extra = self.lower.layers[-6:].float().requires_grad_(True)
        self.lower.layers = self.lower.layers[:-6]
        self.tail.layers = extra + self.tail.layers
        self.core = DecisionProjection(self.condition.in_features, self.tail.config.hidden_size)
        self.core.to(self.condition.weight.device)

    def _inputs(self, encoded, starts):
        m = encoded.memory
        frozen = self.frozen_inputs(encoded, starts)
        here, distance, depth, ids, mask, rotation = frozen
        with torch.no_grad():
            text = self.lower(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        words = self.tail(inputs_embeds=text, attention_mask=mask, use_cache=False).last_hidden_state
        inputs = (here, distance, depth, words.masked_fill(~mask[..., None], 0).bfloat16(),
                  mask, body_in_map(m, rotation))
        return text, inputs, self.departure_features(m, inputs)

    def _start_query(self, text, inputs, features):
        task, valid, nodes, remaining, intent = features
        here, rotation = inputs[0], inputs[-1]
        pose = self.reader.pose(torch.cat((rotation.flatten(1), remaining[:, None].float().log1p()), -1))
        start = nodes[torch.arange(len(here), device=here.device), here] + pose
        x = self.core.read(self.tail, text, valid[:, 1:], task[:, 1:], start[:, None],
                           torch.zeros_like(here), intent[:, 0])
        return x, start

    def _arrival_query(self, state, owner, prefix, done, task):
        keep = torch.arange(prefix.size(1), device=prefix.device)[None] < done[:, None]
        safe = prefix.masked_fill(~keep, -1)
        frame, left = poses(state.map_memory, state.here[owner], state.rotation[owner],
                            safe, state.remaining[owner])
        pose = self.reader.pose(torch.cat((frame, left.clamp_min(0).float().log1p()[..., None]), -1))
        visits = state.nodes[owner[:, None], safe.clamp_min(0)] + pose
        history = torch.cat((state.initial_pose[owner, None], visits), 1)
        return self.core.read(self.tail, state.instruction[owner], state.valid[owner, 1:],
                              task[:, 1:], history, done, task[:, 0])

    def _state(self, m, text, inputs, features, start, intent):
        state = self.departure_context(m, inputs, *features[:-1], intent)
        state.map_memory, state.rotation = m, inputs[-1]
        state.instruction, state.initial_pose = text, start
        return state

    def forward(self, encoded, starts):
        text, inputs, features = self._inputs(encoded, starts)
        x, start = self._start_query(text, inputs, features)
        return self._state(encoded.memory, text, inputs, features, start, self.core.output(x)[:, None])

    def progress(self, state, owner, prefix, count):
        task, left, here = super().progress(state, owner, prefix, count)
        if not prefix.size(1):
            return task, left, here
        x = self._arrival_query(state, owner, prefix, count, task)
        intent = torch.where((count > 0)[:, None], self.core.output(x), task[:, 0])
        return torch.cat((intent[:, None], task[:, 1:]), dim=1), left, here

    def alignment_pairs(self, encoded, starts, prefix):
        """Existing navigation representations, with no next-point or goal targets."""
        text, inputs, features = self._inputs(encoded, starts)
        x, start = self._start_query(text, inputs, features)
        y = features[-1][:, 0]
        if not prefix.size(1):
            return x, y
        state = self._state(encoded.memory, text, inputs, features, start, features[-1])
        owner = torch.arange(len(starts), device=x.device)
        count = (prefix >= 0).sum(1)
        task, _, _ = super().progress(state, owner, prefix, count)
        other = self._arrival_query(state, owner, prefix, count, task)
        return torch.cat((x, other[count > 0])), torch.cat((y, task[count > 0, 0]))


@torch.no_grad()
def initialize_readout(model, tokenizer, maps, samples, batches, out, encode, batch_inputs):
    """Preserve the decoder's input scale with train-only least squares before updating."""
    model.eval()
    pairs, checks = [], []
    seen = set()
    for i, b in enumerate(batches):
        exit_if_paused(out)
        m, ids = maps[b["scene"]], b["ids"]
        if set(ids) & seen:
            raise ValueError("Repeated training ID in decision alignment")
        seen.update(ids)
        encoded = encode(model, m)
        width = max(1, 48000 // len(m.xyz))
        for k in range(0, len(ids), width):
            part = ids[k:k+width]
            starts, _ = batch_inputs(model, tokenizer, m, samples, part)
            history = pad_sequence([torch.tensor(samples[s][1]["goal_prefix"], dtype=torch.long)
                                    for s in part], batch_first=True, padding_value=-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x, y = model.alignment_pairs(encoded, starts, history.to(m.xyz.device))
            (checks if i % 9 == 0 else pairs).append((x.float(), y.float()))
        if i % 50 == 0:
            print("Decision initialization", i, len(seen), flush=True)
        if len(seen) >= 3072:
            break
    model.bank.rows.clear()
    x, y = (torch.cat(items) for items in zip(*pairs, strict=True))
    a, b = (torch.cat(items) for items in zip(*checks, strict=True))
    layer = model.core.output
    initial = (layer(a)-b).square().mean()
    weight, bias = ridge(x, y)
    layer.weight.copy_(weight)
    layer.bias.copy_(bias)
    check = layer(a)
    final = (check-b).square().mean()
    const = (b-y.mean(0)).square().mean()
    if not torch.isfinite(final) or final >= const or final >= initial:
        raise ValueError(f"Failed to initialize the action projection {initial}, {const}, {final}")
    return dict(training_ids=len(seen), fit_states=len(x), check_states=len(a),
                initial=float(initial), constant=float(const), fitted=float(final),
                cosine=float(nn.functional.cosine_similarity(check, b).mean()))
