"""Extract each distinct string once. Node-to-string indices preserve all rows."""
from pathlib import Path

import torch
from torch.nn import functional as F

from .common import dump, file_info, load, read, save

CHECKPOINTS = {
    "neobert": ("chandar-lab/NeoBERT", "5424c8efeea6491b151d62dee55a752165407430"),
    "edgecoder": ("knowledgator/EdgeCoder-31M", "7ca6725c36d460acb68df262e6b3aecb5dea4abe"),
}

# Fixed independent expressions. Never inserted in graph inputs or used as training targets.
DESCRIPTIONS = {
    "pillow": "A soft support for a person's head when sleeping.",
    "light fixture": "A mounted fitting that provides indoor illumination.",
    "chair": "A seat for one person with a backrest.",
    "towel": "An absorbent cloth for drying the body after washing.",
    "mirror": "A reflective surface for checking one's appearance.",
    "curtain": "Hanging fabric drawn across a window for privacy.",
    "television": "An electronic screen for watching broadcast programs.",
    "stool": "A raised seat that typically has no back or arms.",
    "counter": "A fixed work surface for preparing food or serving customers.",
    "lamp": "A device with a bulb and often a shade for local illumination.",
    "sink": "A washbasin with a drain and a tap.",
    "bottle": "A narrow-necked container for liquids.",
    "toilet paper": "A roll of disposable tissue used in the bathroom.",
    "nightstand": "A small bedside table for personal items.",
    "basket": "An open container often woven and used for carrying things.",
    "toilet": "A flushing sanitary bowl with a seat.",
    "sofa": "An upholstered couch seating several people.",
    "flowerpot": "A container filled with soil for growing a plant.",
    "coffee table": "A low surface in front of a couch for drinks and magazines.",
    "shelf": "A horizontal board supporting items for storage or display.",
    "bed": "Furniture with a mattress for sleeping.",
    "desk": "A work surface for writing or using a computer.",
    "rug": "A textile covering laid over part of a floor.",
    "trash can": "A receptacle for discarded waste.",
    "speaker": "A device that converts audio signals into sound.",
    "armchair": "An upholstered seat for one person with arm rests.",
    "cabinet": "Enclosed storage furniture with doors and compartments.",
    "oven": "An enclosed heated appliance for baking food.",
}


def pool(hidden, attention, special):
    keep = attention.bool() & ~special.bool()
    if not keep.any(1).all():
        raise ValueError("no content tokens")
    return F.normalize((hidden.float() * keep.unsqueeze(-1)).sum(1) /
                       keep.sum(1, keepdim=True), dim=1)


@torch.inference_mode()
def encode(name, texts, models, device):
    import transformers
    from transformers import AutoModel, AutoTokenizer

    repo, revision = CHECKPOINTS[name]
    folder = Path(models) / repo.split("/")[1]
    for file in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 *(("model.py", "rotary.py") if name == "neobert" else ("spm.model",))):
        version = folder / ".cache/huggingface/download" / (file + ".metadata")
        if version.read_text().splitlines()[0] != revision:
            raise ValueError(f"{file} revision mismatch, download {repo}@{revision}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model, info = AutoModel.from_pretrained(folder, trust_remote_code=name == "neobert",
                                           local_files_only=True, output_loading_info=True)
    ignored = {"decoder.weight", "decoder.bias"} if name == "neobert" else set()
    if (info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]
            or set(info["unexpected_keys"]) - ignored):
        raise ValueError(info)
    model.requires_grad_(False).to(device).eval()
    config = read(folder / "config.json")
    limit = config.get("max_length") or config["max_position_embeddings"]
    longest = 0

    def batch(strings):
        nonlocal longest
        inputs = tokenizer(strings, padding=True, truncation=False, return_tensors="pt",
                           return_special_tokens_mask=True).to(device)
        longest = max(longest, inputs.input_ids.size(1))
        if longest > limit:
            raise ValueError(f"exceeded {repo} configuration")
        output = model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
        return pool(output.last_hidden_state, inputs.attention_mask, inputs.special_tokens_mask)

    vectors = torch.cat([batch(texts[i:i+64]).cpu() for i in range(0, len(texts), 64)])
    if (vectors.shape != (len(texts), config["hidden_size"]) or
            not torch.allclose(vectors.norm(dim=1), torch.ones(len(texts)), atol=1e-5)):
        raise ValueError("invalid text vectors")
    shortest = min(range(len(texts)), key=lambda i: len(texts[i]))
    similarity = float(batch([texts[shortest]])[0].cpu() @ vectors[shortest])
    if similarity < .9999:
        raise ValueError("padding changed text representation")
    return vectors, dict(checkpoint=repo, revision=revision, tokenizer=type(tokenizer).__name__,
                         tokenizer_revision=revision, transformers=str(transformers.__version__),
                         config=config, parameters=sum(p.numel() for p in model.parameters()),
                         max_tokens_observed=longest, dimension=vectors.size(1),
                         padding_test_cosine=similarity, frozen=True, weights=file_info(folder / "model.safetensors"),
                         pooling="attention mask mean excluding special tokens", normalization="L2")


def cache(out, models, device):
    lookup, rows = {}, {}
    for scene in read(out / "audit.json")["maps"]:
        g = load(out / "graphs" / f"{scene}.pt")
        rows[scene] = dict(ids=g["ids"], text_index=torch.tensor(
            [lookup.setdefault(t, len(lookup)) for t in g["texts"]]))
    save(out / "text_index.pt", dict(texts=list(lookup), rows=rows))
    dump(out / "descriptions.json", DESCRIPTIONS)
    for name in CHECKPOINTS:
        vectors, meta = encode(name, list(lookup) + list(DESCRIPTIONS.values()), models, device)
        save(out / f"{name}.pt", dict(vectors=vectors[:len(lookup)], gallery=vectors[len(lookup):],
                                       metadata=meta))
        print(name, vectors.shape, meta, flush=True)


def strip_features(text):
    if text.startswith('Node type: region.'):
        return '\n'.join(line for line in text.splitlines() if not line.startswith('Features:'))
    return text


def strict_contract(meta, strings):
    from .config import STRICT, identity
    return dict(policy=STRICT, template='text_of_v1', model=identity(meta),
                text_ids=[identity(t) for t in strings])


def cache_strict(root, models, device, name):
    """Encode distinct sanitized strings. The index maps original rows to sanitized text."""
    strings = [strip_features(t) for t in load(root / 'text_index.pt')['texts']]
    unique = sorted(set(strings))
    vectors, meta = encode(name, unique, models, device)
    original = load(root / f'{name}.pt')['metadata']
    for key in ('checkpoint', 'revision', 'dimension', 'normalization', 'pooling', 'tokenizer_revision'):
        if meta[key] != original[key]:
            raise ValueError(f'Strict text mismatch: {key}')
    lookup = {t:i for i,t in enumerate(unique)}
    save(root / f'{name}.strict.pt', dict(contract=strict_contract(original, strings),
         vectors=vectors[[lookup[t] for t in strings]], metadata=meta))
