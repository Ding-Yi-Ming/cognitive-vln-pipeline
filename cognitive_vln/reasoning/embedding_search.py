"""Non-generative semantic retrieval over map facts and the detector's actual vocabulary.

No stage prediction: the last matched mention is only a soft destination hint for
the existing candidate/online-search interfaces. The original instruction remains
the ranker's authority. All retrieved categories/attributes originate in the index.
"""
import json
import string
from time import perf_counter

import numpy as np

from .task_query import canonical, query
from ..mapping.object_vocabulary import (known_object_category, plausible_object_mention,
                                    KNOWN_OBJECTS, detector_prompt_candidates)
from .semantic_atoms import atom, GENERIC

# Only remove empty/function-word spans, not interpret instructions or extract stages.
FUNCTION_WORDS = set(("a an the and or of to in on at by from for with as then "
                      "you your it its is are be this that there here go walk move "
                      "head enter leave exit turn stop wait continue pass through "
                      "past beside near next left right around until after "
                      "before across towards toward forward back up down into out").split())
PUNCTUATION = str.maketrans({c: " " for c in string.punctuation if c != "'"})


def words(text):
    return text.casefold().translate(PUNCTUATION).split()


def phrases(instruction, maximum=5):
    tokens = words(instruction)
    return [(start, end, " ".join(tokens[start:end]))
            for start in range(len(tokens)) for end in range(start+1, min(len(tokens), start+maximum)+1)
            if tokens[start] not in FUNCTION_WORDS and tokens[end-1] not in FUNCTION_WORDS]


def index_rows(data, vocabulary):
    """Index observed categories, aliases, distinguishing attributes and real approaches."""
    vocabulary = tuple(vocabulary)
    rows = {}

    def add(text, q, source):
        if not isinstance(text, str) or not words(text):
            return
        try:
            q = query(q)
        except (ValueError, TypeError):
            return
        phrase = " ".join(words(text))
        if not phrase or all(t in FUNCTION_WORDS for t in phrase.split()):
            return
        key = (phrase, json.dumps(q, sort_keys=True))
        # Prefer actual map evidence if the same candidate is in both sources.
        rows.setdefault(key, {"text": phrase, "query": q, "source": source})

    semantic = data["semantic"]
    for region in semantic["regions"].values():
        category = region["category"]
        if category not in GENERIC:
            add(category, {"kind": "region", "category": category}, "map")
        # A room feature is evidence for a room, not a new object observation.
        for feature in region.get("features", []):
            if category not in GENERIC:
                add(feature + " room", {"kind": "region", "category": category}, "map")
    for obj in semantic["entities"].values():
        if obj.get("status") == "rejected":
            continue
        category = obj["category"]
        base = {"kind": "object", "category": category}
        names = sorted({category, obj.get("name", category), *obj.get("aliases", [])})
        attrs = obj.get("attributes", {})
        valid_attrs = {k:v for k,v in attrs.items() if atom(k,3) and atom(v)}
        for name in names:
            add(name, base, "map")
            for k,v in valid_attrs.items():
                add(f"{v} {name}", {**base, "attributes": {k:v}}, "map")
            if 1 < len(valid_attrs) <= 3:
                add(" ".join([*valid_attrs.values(), name]), {**base, "attributes": valid_attrs}, "map")
            for approach in obj.get("targets", []):
                relation = approach.get("kind")
                if relation in {"foot_of_bed", "head_of_bed"}:
                    add(relation.replace("_", " "), {**base, "relation": relation}, "map")
                elif relation in {"front", "behind", "middle", "left_side", "right_side"}:
                    add(f"{relation.replace('_', ' ')} of {name}", {**base, "relation": relation}, "map")
    for label in sorted(set(vocabulary)):
        if isinstance(label, str):
            # PF labels may have comma-separated spelling variants.
            for name in label.replace("_", " ").split(","):
                name = name.strip()
                if atom(name):
                    add(name, {"kind": "object", "category": name}, "detector_vocabulary")
    # Family query terms may not themselves be detector prompts. Preserve the
    # requested category and let task_query distinguish exact vs family matches.
    for label in sorted(set(KNOWN_OBJECTS.values()) - set(vocabulary)):
        if detector_prompt_candidates(label, vocabulary):
            add(label, {"kind": "object", "category": label}, "language_family_hint")
    return list(rows.values())


class EmbeddingSearch:
    def __init__(self, worker, data, vocabulary, settings):
        self.worker = worker
        self.settings = settings
        self.rows = index_rows(data, vocabulary)
        self.cache = {}
        self.calls = 0
        self.tokens = 0
        self.model_seconds = 0.
        self.matrix = self.encode([row["text"] for row in self.rows]) if self.rows else None

    def encode(self, texts):
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        for offset in range(0, len(missing), 128):
            batch = missing[offset:offset+128]
            result = self.worker.call({"texts": batch})
            vectors = np.asarray(result["vectors"], dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(batch) or not np.isfinite(vectors).all():
                raise ValueError("invalid embedding response")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if np.any(norms <= 0):
                raise ValueError("zero text embedding")
            self.cache.update(zip(batch, vectors / norms))
            self.calls += 1
            self.tokens += int(result.get("input_tokens", 0))
            self.model_seconds += float(result.get("seconds", 0))
        return np.stack([self.cache[text] for text in texts])

    def search(self, instruction):
        start_clock = perf_counter()
        previous = (self.calls, self.tokens, self.model_seconds)
        spans = phrases(instruction, self.settings.get("max_phrase_words", 5))
        empty = {"route_targets": [], "goal_targets": []}
        matches = []
        if self.rows and spans:
            texts = [span[2] for span in spans]
            similarity = self.encode(texts) @ self.matrix.T
            by_text = {}
            for i,row in enumerate(self.rows):
                by_text.setdefault(row["text"], []).append(i)
            threshold = float(self.settings.get("min_similarity", .72))
            hits = []
            tokens = words(instruction)
            for j,(start,end,text) in enumerate(spans):
                if not plausible_object_mention(tokens, start, end):
                    continue
                exact = by_text.get(text, [])
                alias = known_object_category(text, strip_modifiers=False)
                alias_rows = [i for i in by_text.get(alias, [])
                              if self.rows[i]["query"]["kind"]=="object"] if alias else []
                if exact:
                    choices = exact
                elif alias_rows:
                    # Resolve checked language aliases without asserting a visual subtype.
                    choices = alias_rows
                else:
                    # Compare nearby phrases in the learned vector space, not full-sentence JSON.
                    index = int(np.argmax(similarity[j]))
                    choices = [index] if similarity[j,index] >= threshold else []
                for i in choices:
                    row = self.rows[i]
                    score = float(similarity[j,i])
                    hits.append({"start": start, "end": end, "phrase": text,
                                 "exact_text": bool(exact), "coarse_alias": not exact and bool(alias_rows),
                                 "similarity": round(score, 5), **row})
            # Specific literal phrases beat their nested labels. Soft matches fill only
            # uncovered spans. Keep map evidence ahead of vocabulary-only ties.
            hits.sort(key=lambda h: (not (h["exact_text"] or h["coarse_alias"]),
                                     -(h["end"]-h["start"]) if h["exact_text"] or h["coarse_alias"] else 0,
                                     -h["similarity"] if not (h["exact_text"] or h["coarse_alias"]) else 0,
                                     h["source"] != "map", h["start"], h["text"]))
            occupied = set()
            for hit in hits:
                positions = set(range(hit["start"], hit["end"]))
                if occupied & positions:
                    continue
                occupied |= positions
                matches.append(hit)
            matches.sort(key=lambda h:(h["start"],h["end"]))
        if matches:
            # Recency is a weak retrieval heuristic, NOT an inferred goal or progress.
            goal = matches[-1]["query"]
            route = []
            for hit in matches[:-1]:
                q = hit["query"]
                if q != goal and q not in route:
                    route.append(q)
            empty = {"route_targets": route[:6], "goal_targets": [goal]}
        return empty, {"status": "ok", "method": "embedding_phrase_retrieval",
                       "matches": matches, "destination_hint": "last_matched_mention_not_verified",
                       "encoder_calls": self.calls - previous[0],
                       "encoder_input_tokens": self.tokens - previous[1],
                       "encoder_seconds": self.model_seconds - previous[2],
                       "seconds": perf_counter() - start_clock}

    def label_similarity(self, target, labels):
        """Actual detection labels only; score is relevance, not visual identity proof."""
        if not labels:
            return {}
        texts = [" ".join(words(label)) for label in labels]
        target_text = " ".join(words(target["category"]))
        valid = [(label,text) for label,text in zip(labels,texts) if text]
        if not valid or not target_text:
            return {}
        vectors = self.encode([target_text, *[text for _,text in valid]])
        return {label: float(score) for (label,_),score in zip(valid, vectors[1:] @ vectors[0])}

