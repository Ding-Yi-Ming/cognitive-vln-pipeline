"""Single measured-surface identity policy, separate from mask inheritance."""

PROTOCOL = "one_way_measured_identity_80_v1"
IDENTITY_CONTAINMENT = .80
MIN_SHARED_CELLS = 12
OBSERVATION_INHERITANCE_CONTAINMENT = .995

def contained(shared, target_cells, *, fraction=IDENTITY_CONTAINMENT):
    """Check a directed donor's measured surface only; no carrier ratio."""
    return target_cells > 0 and shared >= MIN_SHARED_CELLS and shared >= fraction * target_cells
