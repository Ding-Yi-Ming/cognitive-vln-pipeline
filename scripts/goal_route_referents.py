"""Training-only supervision for explicit final landmark mentions and co-start goals."""

from collections import Counter, defaultdict
from contextlib import contextmanager
import math
import re

import torch

from goal_route_dagger import contrast_loss
from keypoint_world import prepare_scene


# Match the head of a noun phrase. "Toilet paper" is not a toilet, and a
# "door next to the table" does not make the table a labelled destination.
_NAMES = """
sofa couch couches sofas loveseat
table tables
sink sinks washbasin
bed beds
chair chairs armchair armchairs
desk desks
toilet toilets
refrigerator fridge
piano
vase vases
mirror mirrors
lamp lamps
fireplace
bathtub tub
television tv
plant plants
stove
oven
bookshelf bookshelves bookcase
bench benches
counter countertop
cabinet cabinets
dresser
nightstand
stool stools
window windows
painting paintings picture pictures
"""
NOUN = {term: line.split()[0] for line in _NAMES.splitlines() for term in line.split()}
STOP = re.compile(
    r"\b(?:stop|stand|wait|pause|halt|stay|remain)\s+"
    r"(?:(?:right|just|directly|immediately)\s+)?"
    r"(?:in front of|beside|near|by|next to|at|behind|to the (?:left|right) of|"
    r"alongside|close to|on the (?:left|right) of)\s+(?:(?:the|a|an|this|that)\s+)?"
    r"(?:(?:wooden|glass|large|small|brown|white|black|green|red|far|big|blue|"
    r"dining|coffee|round|gray|grey|leather|long|kitchen|first|second|closest|yellow|"
    r"tall|metal|nearest|double|single|end|next|bedside|bathroom|beige|wicker|padded|"
    r"movable|reception|last|color|coloured|colored|square|side|floor|wood)\s+){0,4}"
    r"(?P<name>" + "|".join(NOUN) + r")\b"
    r"(?:\s+(?:on|to) (?:your|the) (?:right|left))?"
    r"(?:[\s,.!]+(?:and )?(?:you(?:'re| are) done|"
    r"(?:you|we)(?: have)? (?:reached|arrived at) (?:the |your |our )?(?:destination|point)|"
    r"that (?:is|will be|would be) (?:your |the )?(?:final )?(?:destination|end point)))?"
    r"[\s.,!]*$", re.I)
CATEGORY = re.compile(r"^Category: ([^.]+)\.$", re.M)
# These compounds change the kind of object. A map that only says
# "table" gives no evidence for a particular type of table.
SUBTYPES = {"dining table", "coffee table", "side table", "kitchen table", "bedside table",
            "dining chair", "floor lamp", "armchair"}
TYPE_ALIASES = {"end table": "side table", "coffe table": "coffee table"}
PLURALS = {"sofas", "couches", "tables", "sinks", "beds", "chairs", "armchairs",
           "desks", "toilets", "vases", "mirrors", "lamps", "plants", "bookshelves",
           "benches", "cabinets", "stools", "windows", "paintings", "pictures"}


def object_type(description):
    match = CATEGORY.search(description)
    if match:
        name = match[1].strip().casefold()
        return TYPE_ALIASES.get(name, name)


def category(description):
    name = object_type(description)
    if name:
        return NOUN.get(name.split()[-1])


def requested_type(text, span):
    start, end = span
    word = text[start:end].casefold()
    if word in ("armchair", "armchairs"):
        return "armchair"
    parts = text[:start].lower().split()
    if parts:
        phrase = parts[-1] + " " + NOUN[word]
        if phrase in SUBTYPES or phrase in TYPE_ALIASES:
            return TYPE_ALIASES.get(phrase, phrase)


def mention(text):
    match = STOP.search(text)
    if match and not re.search(r"\b(?:never|not|don't)\s+$", text[:match.start()], re.I):
        return NOUN[match["name"].lower()], match.span("name")


def token_positions(offsets, span):
    """The reader prepends a pose and strips both NeoBERT special tokens."""
    begin, end = span
    pos = [j for j, (lo, hi) in enumerate(offsets) if lo < end and hi > begin]
    if (not pos or pos[0] == 0 or pos[-1] >= len(offsets)-1 or
            offsets[pos[0]][0] != begin or offsets[pos[-1]][1] != end or
            any(offsets[a][1] != offsets[b][0] for a,b in zip(pos,pos[1:]))):
        raise ValueError("Landmark tokens do not exactly cover the target noun")
    return pos


def landmark_options(memory, rows, descriptions, skipped=None):
    """Derive positives only from the training end and its actual local memory."""
    if not hasattr(memory.index, "_route_observations"):
        memory.index._route_observations = prepare_scene(memory)
    local = memory.index._route_observations[1].tolist()
    links = defaultdict(set)
    a,b = memory.links[:, memory.link_features[:, -1].bool()].tolist()
    for obj, node in zip(a, b, strict=True):
        links[obj].add(node)
    kinds = {i: category(descriptions[i]) for i in links}
    types = {i: object_type(descriptions[i]) for i in links}
    regions = memory.members.bool().cpu().numpy()
    skipped = skipped if skipped is not None else Counter()
    by_type = defaultdict(set)
    for obj, name in kinds.items():
        if name:
            by_type[name].add(obj)
    for eid, row, name, span in rows:
        end = row["labels"][-1]
        endpoint = int(memory.index.rows[end])
        if endpoint != row["route"][-1] or endpoint not in row["stops"]:
            raise ValueError("Landmark supervision needs the actual demonstration endpoint")
        nearby = {u for u in local[end] if kinds.get(u)}
        same = by_type[name]
        subtype = requested_type(row["text"], span)
        compatible = {u for u in same if not subtype or types[u] == subtype}
        positive = nearby & compatible
        if not positive:
            skipped["unconfirmed_subtype" if nearby & same else "no_local_match"] += 1
            continue
        # A proximity shortlist is not an instance label. In particular,
        # never pick the closest among several sinks or a chair in the next room.
        word = row["text"][slice(*span)].casefold()
        if len(positive) > 1 and (word not in PLURALS or
                                 not all(endpoint in links[u] for u in positive)):
            skipped["ambiguous"] += 1
            continue
        # A physical object can have several approach sites outside the precise reward set.
        context = row.get("context_stops", row["stops"])
        if not all(endpoint in links[u] or
                   ((regions[endpoint] & regions[u]).any() and not links[u].isdisjoint(context))
                   for u in positive):
            skipped["weak_location"] += 1
            continue
        # Never contrast against another instance visible from an acceptable stop.
        protected = {u for k in context for u in local[memory.index.column[k]] if u >= 0}
        distance = memory.index.tree(row["route"][0])[0]
        far = {u for u in compatible - protected
               if any(distance[memory.index.column[p]] < float("inf") for p in links[u])}
        # A generic table in an underspecified map could be the dining table.
        # Unconfirmed instances of the same class are not negative labels.
        others = nearby - same
        if others or far:
            yield eid, dict(noun=name, span=list(span), positive=sorted(positive),
                            local=sorted(others), distant=sorted(far))
        else:
            skipped["no_rival"] += 1


def attach_landmarks(maps, samples, text_index, tokenizer):
    grouped = defaultdict(list)
    counts = Counter()
    for eid, (scene, row) in samples.items():
        found = mention(row["text"])
        if found:
            grouped[scene].append((eid, row, *found))
            counts["mentions"] += 1
    for scene, group in grouped.items():
        m = maps[scene]
        entry = text_index["rows"][scene]
        if entry["ids"] != m.ids:
            raise ValueError("Landmark metadata does not match the map")
        descriptions = [text_index["texts"][i] for i in entry["text_index"].tolist()]
        options = list(landmark_options(m, group, descriptions, counts))
        if not options:
            continue
        encoded = tokenizer([samples[i][1]["text"] for i,_ in options], add_special_tokens=True,
                            return_offsets_mapping=True, truncation=False)
        for (eid, label), offsets, ids in zip(options, encoded["offset_mapping"],
                                               encoded["input_ids"], strict=True):
            row = samples[eid][1]
            label["positions"] = token_positions(offsets, label["span"])
            label["tokens"] = [ids[p] for p in label["positions"]]
            row["landmark"] = label
            counts[row["source"]] += 1
            counts["multiple"] += len(label["positive"]) > 1
            counts["same_type_rival"] += bool(label["distant"])
    return dict(counts)


def attach_pairs(maps, samples):
    """Give actual commands at the same policy input competing destination sets."""
    poses = defaultdict(list)
    for eid, (scene, row) in samples.items():
        poses[scene, row["route"][0], tuple(row["raw_start"]), tuple(row["rotation"])].append(eid)
    counts = Counter()
    for (scene, _, _, _), group in poses.items():
        if len(group) < 2:
            continue
        index = maps[scene].index
        commands = {i: re.sub(r"\W+", " ", samples[i][1]["text"].lower()).strip()
                    for i in group}
        stops = {i: frozenset(samples[i][1]["stops"]) for i in group}
        for i in group:
            choices = [j for j in group if stops[i].isdisjoint(stops[j])]
            if not choices or any(commands[i] == commands[j] for j in choices):
                continue
            # One contrast per instruction, independent of the number of
            # paraphrases written for any particular competing destination.
            rival = sorted({int(index.column[u]) for j in choices for u in stops[j]})
            row = samples[i][1]
            row["co_start"] = dict(peers=choices, negative=rival)
            counts[row["source"]] += 1
    return dict(counts)


def pair_loss(scores, sites, rows):
    indices = [j for j,r in enumerate(rows) if "co_start" in r]
    if not indices:
        return scores.new_zeros(())
    negatives = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(rows[j]["co_start"]["negative"]) for j in indices],
        batch_first=True, padding_value=-1).to(scores.device)
    return contrast_loss(scores[indices], sites[indices], negatives).sum() / len(rows)


@contextmanager
def map_read(reader, enabled):
    """Observe existing projected keys and queries, with no change to SDPA or its output."""
    if not enabled:
        yield None
        return
    attention = reader.rounds[-1][0].attend
    query, kv = [], []
    handles = [op.register_forward_hook(lambda module, inputs, value, dest=dest: dest.append(value))
               for op, dest in ((attention.query, query), (attention.kv, kv))]
    try:
        yield (query, kv, attention.heads)
    finally:
        for handle in handles:
            handle.remove()


def referent_loss(projections, rows, size, *, audit=False, records=None):
    """Conditional mass on any compatible instance among nearby and same-class rivals."""
    queries, keys, heads = projections
    q = queries[0] if len(queries) == 1 else torch.cat(queries)
    kv = keys[0] if len(keys) == 1 else torch.cat(keys)
    if len(q) != len(rows) or kv.shape != (len(rows), 2*size, 2*q.size(-1)):
        raise ValueError("Expected a departure read of native and contextual map tokens")
    dense = records is not None
    if not dense:
        records = [(i, r["landmark"]) for i, r in enumerate(rows) if "landmark" in r]
    if not records:
        return q.new_zeros(()), []
    which = [i for i,_ in records]
    objects = [z["positive"] + (z["negative"] if dense else z["local"] + z["distant"])
               for _,z in records]
    phrases = [z["positions"] for _, z in records]

    def pad(groups):
        return torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in groups], batch_first=True, padding_value=-1).to(q.device)

    idx = torch.tensor(which, device=q.device)
    col, word = pad(objects), pad(phrases)
    take = q[idx[:, None], word.clamp_min(0)].unflatten(-1, (heads, -1))
    # Both map views describe the same instance. Compare the combined mass
    # across views, then average over subwords and heads without assigning roles.
    key_rows = torch.stack((col.clamp_min(0), col.clamp_min(0) + size), -1)
    selected = kv[idx[:, None, None], key_rows, :q.size(-1)].unflatten(-1, (heads, -1))
    with torch.autocast(q.device.type, enabled=False):
        scores = torch.einsum("bthd,bovhd->bthov", take.float(), selected.float())
        scores = (scores / take.size(-1)**0.5).logsumexp(-1)
        legal = col.ge(0)
        npos = torch.tensor([len(z["positive"]) for _,z in records], device=q.device)
        positive = torch.arange(col.size(1), device=q.device)[None] < npos[:, None]
        logp = scores.masked_fill(~legal[:, None, None], -torch.inf).log_softmax(-1)
        logp = logp.masked_fill(word[:, :, None, None] < 0, -torch.inf)
        norm = ((word >= 0).sum(1) * heads).log()
        # Exclude padding BEFORE logsumexp in the gradient path.
        allowed = positive[:, None, None] & (word[:, :, None, None] >= 0)
        nll = norm - logp.masked_fill(~allowed, -torch.inf).logsumexp((1,2,3))
    proof = []
    if audit:
        prob = logp.detach().logsumexp((1,2)) - norm[:, None]
        winners = col.gather(1, prob.argmax(-1)[:, None]).flatten().tolist()
        for (row,z), guess, item in zip(records, winners, nll.detach().tolist(), strict=True):
            proof.append(dict(row=row, **z, preferred=guess, mass=math.exp(-item)))
    if dense:
        nll = nll * nll.new_tensor([z["weight"] for _, z in records])
    return nll.sum() / len(rows), proof
