"""Shared heading conversion."""
from ..habitat import signed_turn

def yaw_from_forward(forward):
    return signed_turn([0, 0, -1], forward)
