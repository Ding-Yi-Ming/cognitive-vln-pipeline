import numpy as np
import pytest

from scripts.audit_map_policy_goals import candidates, mass_choice


def test_endpoint_separation_uses_both_directions_and_keeps_only_reachable():
    scores = np.array([0.0, 2.0, -np.inf, 1.0, 0.0])
    cost = np.full((5, 5), np.inf)
    np.fill_diagonal(cost, 0)
    cost[1, 3] = 2.5
    cost[0, 1] = 1.2
    cost[1, 4] = 3.0
    raw, spread = candidates(scores, cost, 3)
    assert raw == [1, 3, 0, 4]
    assert spread == [1, 4]
    assert candidates(scores, cost, 3, limit=1) == ([1], [1])


def test_endpoint_pooling_neither_uses_ground_truth_nor_picks_unreachable_sources():
    # The strongest point stands alone. Two lower-probability neighbors form a mode.
    z = np.array([0.0, -0.1, -0.2, -np.inf])
    cost = np.array([[0, 4, 6, 1], [4, 0, 1, 2], [6, 5, 0, 3], [1, 1, 1, 0.0]])
    assert mass_choice(z, cost, 3) == 1
    assert mass_choice(z + 1000, cost, 3) == 1
    assert mass_choice(z, cost, 1) == 0
    with pytest.raises(ValueError):
        mass_choice(np.full(4, -np.inf), cost, 3)
