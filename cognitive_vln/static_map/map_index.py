"""Validate the flat node table and direct object-to-approach links."""

import torch
from .data import KINDS, RELATIONS


def build_index(g):
    kind, edge, rel = g["kind"], g["edge"], g["rel"]
    n = len(kind)
    if (
        not n
        or kind.shape != (n,)
        or (kind < 0).any()
        or (kind >= len(KINDS)).any()
        or edge.shape != (2, len(rel))
        or (edge < 0).any()
        or (edge >= n).any()
        or (rel < 0).any()
        or (rel >= len(RELATIONS)).any()
    ):
        raise ValueError("Invalid node table or edges")
    endpoints = [
        ("geometry", "geometry"),
        ("object", "approach"),
        ("approach", "geometry"),
        ("object", "geometry"),
        ("portal", "geometry"),
    ]
    expected = kind.new_tensor([[KINDS.index(a), KINDS.index(b)] for a, b in endpoints])
    if not torch.equal(kind[edge].T, expected[rel]):
        raise ValueError("Invalid edge endpoint type")
    links = edge[:, rel == RELATIONS.index("object_approach")]
    return dict(object_approach_index=torch.unique(links.T, dim=0).T.contiguous())


def validate_index(g, idx):
    ref = build_index(g)
    if ref.keys() != idx.keys():
        raise ValueError("index fields")
    for key, v in ref.items():
        if idx[key].dtype != v.dtype or not torch.equal(idx[key].cpu(), v):
            raise ValueError(key)
