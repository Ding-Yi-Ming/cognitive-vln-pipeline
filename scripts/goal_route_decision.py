"""Full Qwen text model as the graph decision network.

Sequence: the static map, untruncated instruction, then (pose, action) pairs.
Action i can see exactly i committed legs. The final site is never an input.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from goal_route_qwen import load_backbone
from keypoint_diffusion import NodeDiffusion
from keypoint_goal_route import Decision, GoalRoutePolicy
from keypoint_language import InstructionBank
from keypoint_layers import FlatGraph, mlp
from keypoint_ordered import metric_depth, poses
from keypoint_plan import PlanContext, RoutePolicy, departure
from keypoint_world import AlongRoute
from keypoint_yaw import body_in_map
from qwen_map_prefix import checkpoint_map, from_map


def teacher_points(targets):
    """Expose intermediate arrivals for causal parallel training, never the final label."""
    slots = torch.arange(targets.size(1) - 1, device=targets.device)
    return targets[:, :-1].masked_fill(slots >= (targets >= 0).sum(1)[:, None] - 1, -1)


def pack_steps(words, mask, locations, query):
    """Pack each real instruction immediately followed by its start and arrivals."""
    poses_and_actions = torch.stack((locations, query.expand_as(locations)), 2).flatten(1, 2)
    width = words.size(1)
    merged = torch.cat((words, poses_and_actions), 1)
    columns = torch.arange(merged.size(1), device=words.device)[None]
    n = mask.sum(1, keepdim=True)
    indices = torch.where(columns < n, columns, columns - n + width)
    selected = merged.gather(1, indices.clamp_max(merged.size(1)-1)[..., None].expand_as(merged))
    ends = n + torch.arange(1, poses_and_actions.size(1), 2, device=words.device)
    return selected.masked_fill((columns > ends[:, -1:])[..., None], 0), ends


@dataclass
class Scene:
    memory: object
    cache: object
    sites: torch.Tensor


@dataclass
class Context(PlanContext):
    map_memory: object
    rotation: torch.Tensor
    cache: object
    words: torch.Tensor
    actions: torch.Tensor
    history: torch.Tensor | None


class FullQwenPolicy(nn.Module):
    """Qwen owns map-language-history interaction. The original route heads execute it."""

    boundary_tokens = False
    plan = GoalRoutePolicy.plan
    objective = GoalRoutePolicy.objective
    count_logits = GoalRoutePolicy.count_logits
    select = RoutePolicy.select

    def __init__(self, cfg, text):
        super().__init__()
        self.budget = cfg["policy"]["edge_budget"]
        self.radius = cfg["navigation"]["success_m"]
        self.bank = InstructionBank()
        self.qwen = text.float().requires_grad_(True)
        self.map_encoder = FlatGraph(cfg)
        d = cfg["model"]["hidden_dim"]
        hidden = text.config.hidden_size
        self.pose = mlp(10, d//2, d)
        self.spatial = mlp(10, d//2, d)
        self.norm = nn.LayerNorm(d)
        self.project = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden, bias=False))
        self.action = nn.Parameter(torch.empty(hidden))
        scale = float(text.embed_tokens.weight.detach().std())
        nn.init.normal_(self.project[1].weight, std=scale / d**.5)
        nn.init.normal_(self.action, std=scale)
        self.readout = nn.Sequential(nn.LayerNorm(hidden, elementwise_affine=False), nn.Linear(hidden, d))
        self.condition = nn.Linear(d, d, bias=False)
        self.navigation = NodeDiffusion(cfg)
        self.navigation.refine = AlongRoute(cfg, "B")

    def encode(self, m):
        # The full map includes geometry, landmarks and region tokens. Only
        # physical rows are selectable. A fresh graph is made at each update.
        with torch.autocast(m.xyz.device.type, dtype=torch.bfloat16, enabled=m.xyz.is_cuda):
            values = self.project(m.local)[None]
            if len(m.local) > 4800 and torch.is_grad_enabled():
                hidden, cache = checkpoint_map(self.qwen, values)
            else:
                result = self.qwen(inputs_embeds=values, use_cache=True)
                hidden, cache = result.last_hidden_state, result.past_key_values
            sites = m.local[m.rows] + self.readout(hidden[0, m.rows])
        return Scene(m, cache, sites)

    def read_steps(self, m, cache, ids, mask, here, rotation, remaining, prefix):
        columns = here[:, None]
        frames = rotation.flatten(1)[:, None]
        budgets = remaining[:, None]
        if prefix.size(1):
            frame, left = poses(m, here, rotation, prefix, remaining)
            columns = torch.cat((columns, prefix.clamp_min(0)), 1)
            frames = torch.cat((frames, frame), 1)
            budgets = torch.cat((budgets, left), 1)
        pose = self.pose(torch.cat((frames, budgets.clamp_min(0).float().log1p()[..., None]), -1))
        locations = self.project(m.local[m.rows[columns]] + pose)
        words = self.qwen.embed_tokens(ids).to(locations.dtype)
        x, ends = pack_steps(words, mask, locations, self.action.to(words.dtype))
        hidden = self.readout(from_map(self.qwen, cache, x))
        command = hidden[:, :words.size(1)].masked_fill(~mask[..., None], 0)
        actions = hidden[torch.arange(len(ids), device=x.device)[:, None], ends]
        return command, actions

    def predict(self, action, command, nodes, keys, reachable):
        query = self.navigation.query(action)
        goal = torch.bmm(keys, query[..., None]).squeeze(-1).float() / query.size(-1)**.5
        goal = goal.masked_fill(~reachable, -torch.inf)
        expected = torch.bmm(goal.softmax(-1)[:, None], nodes)
        task = torch.cat((action[:, None] + self.condition(expected), command), 1)
        return task, goal

    def forward(self, encoded, starts, *, history=None):
        m = encoded.memory
        here, distance, depth, _, mask, rotation = departure(
            m.index, starts, m.xyz.device, self.budget, include_words=False)
        rotation = body_in_map(m, rotation)
        remaining = torch.full_like(here, self.budget)
        ids = pad_sequence([self.bank.lookup(m.scene, e) for e in starts], batch_first=True).to(here.device)
        if ids.shape != mask.shape or (history is not None and not self.training):
            raise ValueError("Mismatched tokens or supplied evaluation history")
        prefix = history if history is not None else here[:, None][:, :0]
        command, actions = self.read_steps(m, encoded.cache, ids, mask, here, rotation, remaining, prefix)

        # Preserve the action vocabulary's relative geometry and directed reachability.
        xyz = m.xyz[m.rows]
        delta = ((xyz[None] - xyz[here, None]) @ rotation).float()
        radius = delta.norm(dim=-1, keepdim=True)
        reachable = distance.isfinite()
        visited = torch.zeros_like(distance).scatter_(1, here[:, None], 1.)
        graph = torch.stack((distance.masked_fill(~reachable, 0).log1p(), reachable, visited.log1p()), -1)
        features = torch.cat((delta / (1+radius), radius.log1p(), delta / radius.clamp_min(1.e-5), graph), -1)
        nodes = self.norm(encoded.sites[None] + self.spatial(features))
        keys = self.navigation.key(nodes)
        task, goal = self.predict(actions[:, 0], command, nodes, keys, reachable)
        return Context(m.index, task, F.pad(mask, (1, 0), value=True), nodes, here, depth,
                       reachable, remaining, None, keys, goal, m, rotation, encoded.cache,
                       ids, actions, history)

    def decision(self, state, owner, prefix, done):
        m = state.map_memory
        start, remaining = state.here[owner], state.remaining[owner]
        row = torch.arange(len(owner), device=owner.device)
        if prefix.size(1):
            slots = torch.arange(prefix.size(1), device=owner.device)
            confirmed = prefix.masked_fill(slots >= done[:, None], -1)
            _, budget = poses(m, start, state.rotation[owner], confirmed, remaining)
            here = torch.cat((start[:, None], confirmed), 1)[row, done]
            left = torch.cat((remaining[:, None], budget), 1)[row, done]
        else:
            here, left = start, remaining
        costs = metric_depth(m)[here].long()
        if not prefix.size(1):
            task, goal = state.task[owner], state.destination[owner]
        else:
            if state.history is not None:
                # The fast parallel path is valid only for the same confirmed
                # teacher prefix. Reject unrelated histories, including recovery.
                actual = F.pad(state.history[owner], (0, prefix.size(1)))[:, :prefix.size(1)]
                if ((actual != confirmed) & (slots < done[:, None])).any():
                    raise ValueError("Action requested for a different history")
                action = state.actions[owner, done]
            else:
                _, actions = self.read_steps(
                    m, state.cache, state.words[owner], state.valid[owner, 1:], start,
                    state.rotation[owner], remaining, confirmed)
                action = actions[row, done]
            task, goal = self.predict(action, state.task[owner, 1:], state.nodes[owner],
                                      state.keys[owner], costs != 255)
        length = self.navigation.count(task[:, 0]).float()
        mobile = ((costs > 0) & (costs <= left[:, None])).any(-1)
        last = done + (left - 1).clamp_min(0) * mobile
        slots = torch.arange(length.size(1), device=length.device)
        feasible = (slots >= done[:, None]) & (slots <= last[:, None])
        return Decision(goal, task, length.masked_fill(~feasible, -torch.inf), costs, left, here)


def transfer_key(name):
    """Names in the common encoder checkpoint that survive the architecture change."""
    if name.startswith(("map_encoder.", "condition.", "navigation.")):
        return name
    if name.startswith(("reader.spatial.", "reader.pose.", "reader.norm.")):
        return name.removeprefix("reader.")
    if name.startswith("reader.language.adapter."):
        return name.replace("reader.language.adapter.", "readout.", 1)
    if name.startswith("tail.norm."):
        return name.replace("tail.", "qwen.", 1)
    if name.startswith("tail.layers."):
        _, _, layer, rest = name.split(".", 3)
        if layer not in ("0", "1"):
            raise ValueError("Expected the common encoder weights")
        return f"qwen.layers.{22 + int(layer)}.{rest}"
    return None


def load_full(cfg, path, *, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if saved.get("backbone") != "Qwen3.5-0.8B":
        raise ValueError("Expected a Qwen checkpoint")
    tok, text = load_backbone(path)
    if len(text.layers) != 24 or text.config.hidden_size != 1024:
        raise ValueError("Expected Qwen3.5-0.8B")
    model = FullQwenPolicy(cfg, text).cuda()
    if saved.get("full_qwen"):
        model.load_state_dict(saved["weights"], strict=True)
    else:
        transferred = {transfer_key(k): v for k, v in saved["weights"].items() if transfer_key(k)}
        expected = {k for k in model.state_dict() if not k.startswith(("qwen.", "project.", "action"))
                    or k.startswith(("qwen.layers.22.", "qwen.layers.23.", "qwen.norm."))}
        if set(transferred) != expected:
            raise ValueError(f"Invalid transfer: {sorted(set(transferred) ^ expected)}")
        model.load_state_dict(transferred, strict=False)
    if any(not p.requires_grad for p in model.parameters()):
        raise ValueError("The entire decision model must be trainable")
    print("Full Qwen", sum(p.numel() for p in model.qwen.parameters()),
          "total trainable", sum(p.numel() for p in model.parameters()),
          "source", checkpoint, saved["epoch"], flush=True)
    return model, tok
