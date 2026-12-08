"""Opt-in high-node + local-node coverage experiment (no semantic reranking)."""
from itertools import product
from math import isfinite
from string import ascii_uppercase


BASE_LABELS = tuple("ABCDEFGHIJKLMNOP")
PROTOCOL = "all_reachable_high_and_local_v1"


def action_labels(tokenizer, count):
    """Reserve the original A-P and extend with verified, distinct single tokens.

    Never compare unequal-length token sequences or silently truncate choices.
    """
    count = int(count)
    if count < len(BASE_LABELS):
        raise ValueError("action label capacity must include A-P")
    labels, seen = [], set()
    special = set(getattr(tokenizer, "all_special_ids", ()))
    for size in (1, 2, 3):
        for parts in product(ascii_uppercase, repeat=size):
            label = "".join(parts)
            tokens = tokenizer.encode(label, add_special_tokens=False)
            valid = (len(tokens) == 1 and tokens[0] not in seen and tokens[0] not in special
                     and tokenizer.decode(tokens, skip_special_tokens=False) == label)
            if not valid:
                if label in BASE_LABELS:
                    raise ValueError(f"original action label {label} is not a distinct single token")
                continue
            seen.add(tokens[0])
            labels.append(label)
            if len(labels) == count:
                return labels
    raise ValueError(f"tokenizer supplies only {len(labels)} labels for {count} actions")


def wide_node_ids(proposals, goals, high, existing, radius_m):
    """All executable high nodes and all graph-reachable nodes within radius.

    `proposals` is the native expanded route-check output; no GT, semantic score,
    top-K, or direction quota is used. Distances are graph travel costs.
    """
    if not isfinite(radius_m) or radius_m <= 0:
        raise ValueError("wide local radius must be finite and positive")
    return sorted(
        (node for node in proposals if node in goals and node not in existing
         and (node in high or goals[node][0] <= radius_m)),
        key=lambda node: (goals[node][0], node),
    )


def append_wide_options(options, proposals, goals, high, radius_m, labels, materialize):
    """Preserve original options/IDs and add every uncovered eligible node."""
    if tuple(labels[:len(BASE_LABELS)]) != BASE_LABELS or len(set(labels)) != len(labels):
        raise ValueError("invalid wide candidate label bank")
    existing = {row["goal"] for row in options}
    nodes = wide_node_ids(proposals, goals, high, existing, radius_m)
    # Original IDs are kept even when the baseline has fewer than 16 choices.
    if any(row["id"] != labels[i] for i,row in enumerate(options)):
        raise ValueError("baseline action IDs differ from label bank")
    if len(options) + len(nodes) > len(labels):
        raise ValueError("insufficient verified single-token action IDs")
    added=[]
    for node in nodes:
        row=materialize(proposals[node])
        row["id"]=labels[len(options)+len(added)]
        added.append(row)
    result=[*options,*added]
    audit={"protocol":PROTOCOL,"local_radius_m":radius_m,
           "baseline_count":len(options),"total_count":len(result),
           "high_available":sum(n in high for n in proposals),
           "local_available":sum(n in goals and goals[n][0]<=radius_m for n in proposals),
           "added_goals":nodes,"added_high":sum(n in high for n in nodes),
           "added_local_only":sum(n not in high for n in nodes)}
    return result,audit
