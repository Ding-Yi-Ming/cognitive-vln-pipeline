"""Synthetic diagnostic of pretrained and navigation-adapted representations.

The original decoder is used only with the original encoder. Linear probes see
only balanced synthetic sentences and are discarded, never used in navigation.
"""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from keypoint_direction_probe import load, text_cache

COMPASS = ("north", "east", "south", "west")
TURNS = ("left", "right")
ANGLES = (-1, 1)
NOUNS = (
    "chair",
    "desk",
    "lamp",
    "door",
    "sink",
    "bed",
    "stairs",
    "cabinet",
    "mirror",
    "window",
    "bench",
    "table",
    "shelf",
    "painting",
    "piano",
    "clock",
)


def cloze():
    # Give each object both roles. A side-word copier always fails on reverse.
    templates = (
        "The {a} is on the {b}'s {d}. The {x} is on the {y}'s [MASK].",
        "The {a} stands to the {d} of the {b}. The {x} is to the [MASK] of the {y}.",
        "I see the {a} to the {d} of the {b}. So the {x} is to the [MASK] of the {y}.",
        "The {a} is immediately to the {d} of the {b}. Relative to the {y}, the {x} is on the [MASK].",
    )
    for t in templates:
        for a, b in zip(NOUNS[::2], NOUNS[1::2], strict=True):
            for first, second in ((a, b), (b, a)):
                for j, d in enumerate(TURNS):
                    for inv, (x, y) in enumerate(((first, second), (second, first))):
                        yield (
                            "inverse" if inv else "repeat",
                            t.format(a=first, b=second, x=x, y=y, d=d),
                            TURNS,
                            j ^ inv,
                        )
    named = (
        ("I am facing {d}.", "I turn {side} by 90 degrees.", "I am now facing [MASK]."),
        (
            "You face {d}.",
            "You turn 90 degrees to your {side}.",
            "You are now facing [MASK].",
        ),
        (
            "A person is looking {d}.",
            "They turn {side} by a quarter turn.",
            "They now face [MASK].",
        ),
        ("I walk {d}.", "I make a 90 degree {side} turn.", "I am now walking [MASK]."),
        (
            "The robot faces {d}.",
            "It rotates 90 degrees to its {side}.",
            "It is now facing [MASK].",
        ),
        (
            "I start facing {d}.",
            "I turn 90 degrees to the {side}.",
            "My current direction is [MASK].",
        ),
        (
            "You are looking {d}.",
            "You turn {side} by 90 degrees.",
            "You are now looking [MASK].",
        ),
        (
            "My compass says I am facing {d}.",
            "I make a right angle turn to my {side}.",
            "I now face [MASK].",
        ),
    )
    for start, mid, end in named:
        for i, d in enumerate(COMPASS):
            for n in range(3):
                for turns in itertools.product(range(2), repeat=n):
                    text = " ".join(
                        [
                            start.format(d=d),
                            *(mid.format(side=TURNS[j]) for j in turns),
                            end,
                        ]
                    )
                    yield (
                        "heading" + str(n),
                        text,
                        COMPASS,
                        (i + sum(ANGLES[j] for j in turns)) % 4,
                    )


def expressions(part):
    singles = (
        (
            "Turn {d} at the {a} and stop near the {b}.",
            "Go {d} at the {a}, then turn {e} at the {b}.",
        ),
        (
            "Walk to the {a} and turn {d} toward the {b}.",
            "At the {a} turn {d}, and at the {b} turn {e}.",
        ),
        (
            "After the {a}, turn {d} and continue to the {b}.",
            "Turn {d} near the {a}. Then turn {e} by the {b}.",
        ),
        (
            "At the {a} turn {d}. Wait by the {b}.",
            "Walk to the {a} and turn {d}. Go to the {b} and turn {e}.",
        ),
        (
            "Continue past the {a}. Turn {d}. Stop by the {b}.",
            "After reaching the {a}, turn {d}. Once at the {b}, turn {e}.",
        ),
        (
            "When you reach the {a}, turn {d} to reach the {b}.",
            "First turn {d} at the {a}. Next turn {e} at the {b}.",
        ),
        (
            "Go to the {a}, turn {d} and proceed to the {b}.",
            "Proceed to the {a}, turn {d}, continue to the {b}, and turn {e}.",
        ),
        (
            "Pass the {a} and turn {d}. Walk until you see the {b}.",
            "On reaching the {a}, make a {d} turn. At the {b} make a {e} turn.",
        ),
    )
    vocabulary = NOUNS[:8] if part == "fit" else NOUNS[8:]
    for one, two in singles[:4] if part == "fit" else singles[4:]:
        for a, b in zip(vocabulary, vocabulary[1:] + vocabulary[:1], strict=True):
            for i, d in enumerate(("left", "right", "around", "to face forward")):
                yield "word4", one.format(d=d, a=a, b=b), i
            for j, k in itertools.product(range(2), repeat=2):
                s = two.format(d=TURNS[j], e=TURNS[k], a=a, b=b)
                yield "first", s, j
                yield "last", s, k
                if j != k:
                    yield "same_words_order", s, j
                yield "two_turn_heading", s, int(j == k)


def linear(x, y, z):
    # Fixed ridge on centered, mean-pooled contextual states. No hyperparameter search.
    c = x.mean(0, keepdim=True)
    x = x - c
    z = z - c
    labels = torch.nn.functional.one_hot(y).float()
    gram = x @ x.T
    scale = gram.diagonal().mean() * 0.01
    fit = torch.linalg.solve(gram + torch.eye(len(x)) * scale, labels)
    return (z @ x.T @ fit).argmax(1)


def pool(x, ordered):
    x = x.float()
    avg = x.mean(0)
    if not ordered:
        return avg
    # A signed position moment preserves which evidence came earlier. No turn labels.
    time = torch.linspace(-1.0, 1.0, len(x))[:, None]
    return torch.cat((avg, (x * time).mean(0)))


def probes(emb, ordered=False):
    res = {}
    groups = defaultdict(list)
    for part in ("fit", "eval"):
        for name, s, y in expressions(part):
            groups[name, part].append((s, y))
    for name in sorted({g for g, _ in groups}):
        levels = []
        for part in ("fit", "eval"):
            rows = groups[name, part]
            y = torch.tensor([k for _, k in rows])
            if len(set(Counter(y.tolist()).values())) != 1:
                raise ValueError("Unbalanced controls")
            levels.append((torch.stack([pool(emb[s], ordered) for s, k in rows]), y))
        (x, y), (z, gold) = levels
        pred = linear(x, y, z)
        res[name] = {
            "n": len(gold),
            "correct": int((pred == gold).sum()),
            "classes": len(y.unique()),
            "fit": len(y),
        }
    return res


@torch.no_grad()
def run(base, checkpoint, out):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    torch.set_num_threads(2)
    cfg = json.loads((base / "data/config.json").read_text())
    path = Path(cfg["data"]["text_root"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    raw, info = AutoModelForMaskedLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True, output_loading_info=True
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")
    ):
        raise ValueError(info)
    raw = raw.eval().cuda().requires_grad_(False)
    rows = list(cloze())
    predictions = []
    for j in range(0, len(rows), 64):
        batch = rows[j : j + 64]
        tok = tokenizer([s for _, s, _, _ in batch], padding=True, return_tensors="pt")
        ids = tok.input_ids.cuda()
        mask = ids == tokenizer.mask_token_id
        if not (mask.sum(1) == 1).all():
            raise ValueError("Expected one mask")
        logits = (
            raw(input_ids=ids, attention_mask=tok.attention_mask.cuda())
            .logits[mask]
            .float()
            .cpu()
        )
        for (name, s, options, y), x in zip(batch, logits, strict=True):
            ids = [tokenizer.encode(w, add_special_tokens=False) for w in options]
            if not all(len(k) == 1 for k in ids):
                raise ValueError("Split token")
            scores = x[[k[0] for k in ids]]
            predictions.append(
                {
                    "task": name,
                    "text": s,
                    "answer": options[y],
                    "prediction": options[int(scores.argmax())],
                    "correct": int(scores.argmax()) == y,
                }
            )
    texts = sorted({s for part in ("fit", "eval") for _, s, _ in expressions(part)})
    emb = {}
    for j in range(0, len(texts), 64):
        batch = texts[j : j + 64]
        tok = tokenizer(batch, padding=True, return_tensors="pt")
        n = tok.attention_mask.sum(1).tolist()
        hidden = (
            raw.model(
                input_ids=tok.input_ids.cuda(), attention_mask=tok.attention_mask.cuda()
            )
            .last_hidden_state.bfloat16()
            .cpu()
        )
        emb.update({s: hidden[i, 1 : n[i] - 1].clone() for i, s in enumerate(batch)})
    del raw
    result = {"raw_cloze": {}, "raw_probe": probes(emb)}
    for name in sorted({r["task"] for r in predictions}):
        subset = [r for r in predictions if r["task"] == name]
        result["raw_cloze"][name] = {
            "n": len(subset),
            "correct": sum(r["correct"] for r in subset),
        }
    (out / "cloze.json").write_text(json.dumps(predictions))
    print(result, flush=True)
    _, tok, net = load(base, checkpoint)
    trained = {}
    for j in range(0, len(texts), 64):
        trained.update(text_cache(net, tok, texts[j : j + 64]))
    result["adapted_probe"] = probes(trained)
    mapped = {}
    for j in range(0, len(texts), 64):
        subset = texts[j : j + 64]
        x = torch.nn.utils.rnn.pad_sequence(
            [trained[t] for t in subset], batch_first=True
        ).cuda()
        keep = (
            torch.arange(x.shape[1], device=x.device)[None]
            < torch.tensor([len(trained[t]) for t in subset], device=x.device)[:, None]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, _ = net.reader.language(x, keep)
        mapped.update(
            {t: z[i, : len(trained[t])].float().cpu() for i, t in enumerate(subset)}
        )
    result["mapped_probe"] = probes(mapped)
    for name, reps in (("raw", emb), ("adapted", trained), ("mapped", mapped)):
        result[name + "_ordered"] = probes(reps, ordered=True)
    print(result["adapted_probe"], flush=True)
    (out / "language.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "checkpoint", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.base, a.checkpoint, a.out)
