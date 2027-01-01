"""Qwen3.5 text backbone for the same graph reader, route decoder and evaluator."""

from copy import deepcopy
import torch
from torch import nn

from cognitive_vln.map_policy.config import read
from keypoint_goal_route import GoalRoutePolicy
from keypoint_language import InstructionBank
from keypoint_model import FlatGraph


class QwenRoutePolicy(GoalRoutePolicy):
    # The Qwen tokenizer has no NeoBERT-style boundary pair.
    boundary_tokens = False

    def instruction_words(self, frozen, *, prefix_cache=None):
        _, _, _, ids, mask, _ = frozen
        if prefix_cache is not None or ids.shape != mask.shape:
            raise ValueError("Qwen requires the complete instruction and its own token mask")
        with torch.no_grad():
            hidden = self.lower(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        out = self.tail(inputs_embeds=hidden, attention_mask=mask, use_cache=False).last_hidden_state
        return out.masked_fill(~mask[..., None], 0).bfloat16()


def split_qwen(text):
    """Retain the official forward, positions, masks and layer indices on both sides."""
    if len(text.layers) != 24 or text.config.hidden_size != 1024:
        raise ValueError("Expected the 24-layer Qwen3.5-0.8B text model")
    layers, embedding = text.layers, text.embed_tokens
    text.layers = nn.ModuleList()
    text.embed_tokens = None
    lower = deepcopy(text)
    lower.layers = layers[:-2]
    lower.embed_tokens = embedding
    lower.norm = nn.Identity()
    text.layers = layers[-2:]
    return lower.requires_grad_(False).eval(), text.float().requires_grad_(True)


def load_backbone(path):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = Qwen3_5TextConfig.from_pretrained(path, local_files_only=True)
    config._attn_implementation = "sdpa"
    index = read(path / "model.safetensors.index.json")["weight_map"]
    prefix = "model.language_model."
    # Read no vision, language-generation head or multi-token-prediction tensors.
    state = {}
    for name in sorted(set(index.values())):
        with safe_open(path / name, framework="pt", device="cpu") as source:
            for k in source.keys():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = source.get_tensor(k)
    model = Qwen3_5TextModel(config)
    model.load_state_dict(state, strict=True, assign=True)
    return tokenizer, model.cuda().eval()


def load_qwen(cfg, path, *, teacher=None, checkpoint=None, as_decision=False):
    """Initialize navigation from the fused model or restore a text-only Qwen run."""
    if (teacher is None) == (checkpoint is None):
        raise ValueError("Specify exactly one source of navigation weights")
    use = teacher if teacher is not None else checkpoint
    saved = torch.load(use, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint is not None and saved.get("backbone") != "Qwen3.5-0.8B":
        raise ValueError("Expected a Qwen navigation checkpoint")
    depth = saved.get("qwen_depth", 2)
    if depth not in (2, 8) or (as_decision and teacher is not None):
        raise ValueError("The decision model requires an aligned Qwen checkpoint")
    tok, text = load_backbone(path)
    if as_decision or depth == 8:
        from goal_route_decision import QwenDecisionPolicy
        model = QwenDecisionPolicy(cfg)
    else:
        model = QwenRoutePolicy(cfg)
    model.map_encoder = FlatGraph(cfg)
    model.bank = InstructionBank()
    model.lower, model.tail = split_qwen(text)
    model.reader.language.adapter = nn.Sequential(
        nn.LayerNorm(1024, elementwise_affine=False), nn.Linear(1024, cfg["model"]["hidden_dim"]))
    model.cuda()
    if depth == 8:
        model.enable_decision()
    skip = ("lower.", "tail.", "reader.language.adapter.") if teacher is not None else ("lower.",)
    state = {k: v for k, v in saved["weights"].items() if not k.startswith(skip)}
    keys = set(model.state_dict())
    if set(state) != {k for k in keys if not k.startswith(skip)}:
        raise ValueError("Incomplete navigation transfer")
    model.load_state_dict(state, strict=False)
    model.initialize_core = as_decision and depth == 2
    if model.initialize_core:
        model.enable_decision()
    model.source_epoch = saved["epoch"]
    print("Loaded", len(state), "navigation tensors from", use, "epoch", saved["epoch"],
          "parameters", sum(p.numel() for p in model.parameters()),
          "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad),
          "text", sum(p.numel() for m in (model.lower, model.tail) for p in m.parameters()),
          "text blocks", len(model.tail.layers), "text trainable",
          sum(p.numel() for p in model.tail.parameters()), flush=True)
    return model, tok


def match_offsets(source, target):
    """Character overlaps for aligning subwords. Whitespace-only tokens carry no label."""
    if (source.ndim != 2 or target.ndim != 2 or source.size(1) != 2 or target.size(1) != 2
            or (source[:, 1] < source[:, 0]).any() or (target[:, 1] < target[:, 0]).any()):
        raise ValueError("Invalid character span")
    end = torch.minimum(target[:, None, 1], source[None, :, 1])
    start = torch.maximum(target[:, None, 0], source[None, :, 0])
    overlap = (end - start).clamp_min(0).float()
    mass = overlap.sum(1)
    return overlap / mass.clamp_min(1)[:, None], mass > 0


def ridge(x, y, penalty=1.e-3):
    """Find a starting linear projection with an unpenalized bias."""
    if len(x) != len(y) or penalty <= 0 or len(x) < 2:
        raise ValueError("Invalid alignment samples")
    xm, ym = x.mean(0), y.mean(0)
    a = x - xm
    gram = a.T @ a
    gram.diagonal().add_(penalty * len(x))
    weights = torch.linalg.solve(gram, a.T @ (y-ym))
    return weights.T.contiguous(), ym - xm @ weights


@torch.no_grad()
def calibrate(model, tokenizer, samples, temporary, epoch):
    """Fit the new input projection once. All downstream losses remain navigation losses."""
    from keypoint_wait import exit_if_paused

    src = torch.load(temporary, map_location="cpu", mmap=True, weights_only=True)
    rows = src["rows"]
    if epoch != src["epoch"] or len({r["eid"] for r in rows}) != len(rows):
        raise ValueError("Mismatched or duplicate calibration records")
    for r in rows:
        scene, data = samples[r["eid"]]
        if (scene, data["source"], data["text"]) != (r["scene"], r["source"], r["text"]):
            raise ValueError("Instruction or training split changed")
    model.eval()
    adapter = model.reader.language.adapter
    fit, test = [], []
    for i in range(0, len(rows), 32):
        exit_if_paused(temporary.parent)
        group = rows[i:i+32]
        batch = tokenizer([r["text"] for r in group], add_special_tokens=False,
                          return_offsets_mapping=True, padding=True, truncation=False,
                          return_tensors="pt")
        ids, mask = batch.input_ids.cuda(), batch.attention_mask.cuda().bool()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.instruction_words((None, None, None, ids, mask, None))
        x = adapter[0](hidden.float())
        for j, r in enumerate(group):
            weights, keep = match_offsets(r["offsets"], batch.offset_mapping[j])
            if not keep.any() or (keep & ~batch.attention_mask[j].bool()).any():
                raise ValueError("No aligned text or malformed padding")
            y = weights[keep] @ r["values"].float()
            (test if r["test"] else fit).append((x[j, keep.cuda()], y.cuda()))
    if not fit or not test:
        raise ValueError("Require both calibration and check examples")
    train_x, train_y = (torch.cat(t) for t in zip(*fit, strict=True))
    check_x, check_y = (torch.cat(t) for t in zip(*test, strict=True))
    initial = (adapter[1](check_x)-check_y).square().mean()
    weight, bias = ridge(train_x, train_y)
    adapter[1].weight.copy_(weight)
    adapter[1].bias.copy_(bias)
    check = adapter[1](check_x)
    final = (check-check_y).square().mean()
    null = (train_y.mean(0)-check_y).square().mean()
    if not torch.isfinite(final) or final >= null or final >= initial:
        raise ValueError(f"Uninformative text alignment {initial}, {final}, {null}")
    return dict(instructions=len(fit), tokens=len(train_x), heldout_train=len(test),
                heldout_tokens=len(check_x), random_mse=float(initial), constant_mse=float(null),
                fitted_mse=float(final),
                cosine=float(nn.functional.cosine_similarity(check, check_y).mean()))
