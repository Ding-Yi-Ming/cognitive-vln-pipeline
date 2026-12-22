import torch
from .data import KINDS

from .map_index import DIRECT


def memberships(i):
    return i["region_member_rows"], torch.repeat_interleave(
        i["region_member_ptr"].diff(), output_size=len(i["region_member_rows"])
    )


def member_flags(kinds, index):
    """Report which records exist. These flags do not route graph messages."""
    rows, owner = memberships(index)
    types = kinds[rows]
    masks = (
        (types == KINDS.index("object"))
        & ((index["region_member_source"] & DIRECT) != 0),
        (types == KINDS.index("geometry")) | (types == KINDS.index("approach")),
        types == KINDS.index("portal"),
    )
    flags = torch.zeros(
        (len(index["region_rows"]), 3), dtype=torch.bool, device=rows.device
    )
    for j, mask in enumerate(masks):
        flags[owner[mask], j] = True
    return flags
