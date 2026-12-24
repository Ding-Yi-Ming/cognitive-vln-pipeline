from copy import deepcopy

import pytest

from cognitive_vln.map_policy import train
from cognitive_vln.map_policy.config import read, write
from cognitive_vln.static_map.common import load, save


def prepare_run(tmp_path, monkeypatch):
    cfg = {"run": str(tmp_path)}
    (tmp_path / "data").mkdir()
    (tmp_path / "control").mkdir()
    info = {"threshold": 0.25}
    identity = {
        "initialization": info,
        "protocol": {"version": "fixture"},
        "prepared": {"mtime_ns": 12},
    }
    monkeypatch.setattr(train, "run_identity", lambda c, i: identity)
    write(tmp_path / "training.json", {"initialization": info, "identity": identity})
    write(tmp_path / "data/budget.json", {"max_moves": 117})
    write(tmp_path / "control/identity.json", identity)
    control = {
        "epoch": 0,
        "max_moves": 117,
        "threshold": 0.25,
        "split": "val_unseen",
        "episodes": 1839,
        "counts": {"success": 1188},
        "success": 1188 / 1839,
        "spl": 0.6,
        "ndtw": 0.71,
    }
    write(tmp_path / "control/rollout.json", control)
    save(
        tmp_path / "baseline.pt",
        {"epoch": 0, "protocol": identity["protocol"], "closed_loop": None},
    )
    return cfg, identity, control


@pytest.mark.parametrize(
    "success,winner", [(1189, "best_rollout.pt"), (1187, "baseline.pt")]
)
def test_join_preserves_original_and_trained_scores(
    tmp_path, monkeypatch, success, winner
):
    c, _, result = prepare_run(tmp_path, monkeypatch)
    train.compare_control(c, 2, (success, 0.58, 0.69))
    assert load(tmp_path / "baseline.pt")["closed_loop"] == result
    assert read(tmp_path / "training.json")["control"] == result
    assert read(tmp_path / "selection.json") == {
        "epoch": 2,
        "control": [1188, 0.6, 0.71],
        "trained": [success, 0.58, 0.69],
        "recommended": winner,
    }


@pytest.mark.parametrize(
    "field", ["identity", "epoch", "max_moves", "threshold", "episodes"]
)
def test_join_rejects_mismatched_inputs_before_publication(
    tmp_path, monkeypatch, field
):
    c, identity, result = prepare_run(tmp_path, monkeypatch)
    if field == "identity":
        wrong = deepcopy(identity)
        wrong["prepared"]["mtime_ns"] += 1
        write(tmp_path / "control/identity.json", wrong)
    else:
        result[field] += 1
        write(tmp_path / "control/rollout.json", result)
    with pytest.raises(ValueError):
        train.compare_control(c, 2, (1210, 0.64, 0.7))
    assert load(tmp_path / "baseline.pt")["closed_loop"] is None
    assert not (tmp_path / "selection.json").exists()


def test_control_uses_only_validation_and_never_writes_training_checkpoint(
    tmp_path, monkeypatch
):
    c = {"run": str(tmp_path)}
    net = object()
    identity = {"protocol": "test"}

    class Maps:
        valid = frozenset({"house"})

        def refresh(self, data):
            assert data.split == "val_unseen"

    class Dataset:
        def __init__(self, config, split, device):
            assert config is c and split == "val_unseen"
            self.split = split
            self.segments = {"house": []}

    class Validator:
        def __init__(self, config, data):
            assert data.split == "val_unseen"

        def run(self, model, threshold, epoch, out):
            assert model is net and epoch == 0 and threshold == 0.25
            assert out == tmp_path / "control"
            out.mkdir()
            return {
                "split": "val_unseen",
                "episodes": 1839,
                "counts": {"success": 1188},
                "success": 1188 / 1839,
                "spl": 0.6,
                "ndtw": 0.71,
            }

    monkeypatch.setattr(
        train,
        "initial_policy",
        lambda cfg: (
            Maps(),
            net,
            {"threshold": 0.25, "initial_rank": [1188, 0.60, 0.71]},
        ),
    )
    monkeypatch.setattr(train, "run_identity", lambda c, info: identity)
    monkeypatch.setattr(train, "Dataset", Dataset)
    monkeypatch.setattr(train, "ValidationRollout", Validator)
    train.control(c)
    assert read(tmp_path / "control/identity.json") == identity
    assert not (tmp_path / "baseline.pt").exists()
    with pytest.raises(FileExistsError):
        train.control(c)
