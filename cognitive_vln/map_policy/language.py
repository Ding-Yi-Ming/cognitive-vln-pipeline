"""Offline contextual tokens and trainable online adaptation."""

import pickle
from pathlib import Path

import torch
from torch import nn

from ..static_map.common import file_info, load, save
from ..static_map.text import CHECKPOINTS
from .ce_data import corpus
from .config import config, directory, parser, read, write


class Language(nn.Module):
    def __init__(self, m):
        super().__init__()
        d = m["hidden_dim"]
        self.adapter = nn.Sequential(
            nn.LayerNorm(m["text_dim"]),
            nn.Linear(m["text_dim"], d),
        )
        self.encoder = nn.TransformerEncoderLayer(
            d,
            m["attention_heads"],
            m["language_ffn_dim"],
            m["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, words, mask):
        # Frozen contextual NeoBERT tokens already carry word order.
        u = self.encoder(self.adapter(words.float()), src_key_padding_mask=~mask)
        u = self.norm(u).masked_fill(~mask[..., None], 0)
        return u, u.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def _instruction_groups(c, auxiliary):
    if not auxiliary:
        yield from corpus(c).items()
        return
    from .auxiliary import SOURCES

    root = directory(c) / "auxiliary"
    meta = read(root / "sources.json")
    for source in SOURCES:
        groups = {}
        for scene, n in meta["sources"][source]["scenes"].items():
            with (root / f"{source}-{scene}.job").open("rb") as f:
                groups[scene] = [
                    dict(id=e["id"], text=e["text"]) for e in pickle.load(f)
                ]
            if len(groups[scene]) != n:
                raise ValueError("Incorrect auxiliary text count")
        yield source, groups


def verify_features(expected, cached, name):
    if expected.keys() != cached.keys():
        raise ValueError(f"Instruction IDs disagree in {name}")
    for key, (text, vectors) in expected.items():
        old_text, old_vectors = cached[key]
        if (
            text != old_text
            or vectors.dtype != old_vectors.dtype
            or not torch.equal(vectors, old_vectors)
        ):
            raise ValueError(f"Instruction feature mismatch in {name}/{key}")


@torch.inference_mode()
def cache(c, auxiliary=False, verify=False):
    from transformers import AutoModel, AutoTokenizer

    folder = Path(c["data"]["text_root"])
    repo, revision = CHECKPOINTS["neobert"]
    for name in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.py",
        "rotary.py",
    ):
        meta = folder / ".cache/huggingface/download" / (name + ".metadata")
        if meta.read_text().splitlines()[0] != revision:
            raise ValueError(f"NeoBERT revision mismatch: {name}")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model, info = AutoModel.from_pretrained(
        folder, local_files_only=True, trust_remote_code=True, output_loading_info=True
    )
    if any(
        info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")
    ) or set(info["unexpected_keys"]) - {"decoder.weight", "decoder.bias"}:
        raise ValueError(info)
    model.requires_grad_(False).cuda().eval()
    out = directory(c) / ("auxiliary/words" if auxiliary else "words")
    if not verify:
        if out.is_symlink():
            raise ValueError("Refusing to overwrite a shared word cache")
        out.mkdir(parents=True, exist_ok=True)
    total = 0
    files = set()
    for split, scenes in _instruction_groups(c, auxiliary):
        for scene, eps in scenes.items():
            rows = {}
            eps.sort(key=lambda x: len(x["text"]))
            for i in range(0, len(eps), 64):
                batch = eps[i : i + 64]
                inputs = tok(
                    [e["text"] for e in batch],
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                    return_special_tokens_mask=True,
                ).to("cuda")
                if inputs.input_ids.size(1) > model.config.max_length:
                    raise ValueError("Overlength instruction")
                mask = (
                    inputs.attention_mask.bool() & ~inputs.special_tokens_mask.bool()
                ).cpu()
                if not auxiliary:
                    ids = inputs.input_ids.cpu()
                    plain = tok(
                        [e["text"] for e in batch],
                        add_special_tokens=False,
                        truncation=False,
                    )["input_ids"]
                    if any(
                        row[keep].tolist() != tokens or tok.unk_token_id in tokens
                        for row, keep, tokens in zip(ids, mask, plain, strict=True)
                    ):
                        raise ValueError(
                            f"Missing or unknown tokens in {split}/{scene}"
                        )
                hidden = (
                    model(
                        input_ids=inputs.input_ids, attention_mask=inputs.attention_mask
                    )
                    .last_hidden_state.bfloat16()
                    .cpu()
                )
                if (
                    not torch.isfinite(hidden).all()
                    or not mask.any(1).all()
                    or hidden.size(-1) != c["model"]["text_dim"]
                ):
                    raise ValueError("Invalid word features")
                for e, x, keep in zip(batch, hidden, mask):
                    rows[e["id"]] = (e["text"], x[keep])
            file = out / f"{split}-{scene}.pt"
            files.add(file)
            if verify:
                verify_features(rows, load(file), file.stem)
            else:
                save(file, rows)
            total += len(rows)
            if auxiliary:
                print("encoded", split, scene, total, flush=True)
        print("Word features", split, total, flush=True)
    meta = dict(
        count=total,
        repo=repo,
        revision=revision,
        weights=file_info(folder / "model.safetensors"),
    )
    if set(out.glob("*.pt")) != files:
        raise ValueError("Unexpected word cache files")
    if verify:
        if read(out / "metadata.json") != meta:
            raise ValueError("Word cache metadata mismatch")
    else:
        write(out / "metadata.json", meta)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--auxiliary", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cache(config(args.config), args.auxiliary, args.verify)
