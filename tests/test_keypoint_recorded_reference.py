import pytest

import keypoint_world_audit as audit


@pytest.mark.parametrize("split", ["r2r", "val_seen", "rxr-en"])
def test_reference_survives_map_removal_and_rejects_changed_outcomes(tmp_path, monkeypatch, split):
    joint = tmp_path / "joint"
    folder = joint / "best-eval"
    folder.mkdir(parents=True)
    tag = "joint-01"
    (joint / tag).mkdir()
    name = "rxr" if split == "rxr-en" else split
    audit.write(joint / "summary.json", {"tag": tag, name: {"counts": {"success": 1}}})
    audit.write(joint / "selection.json", {"best": tag})
    audit.write(tmp_path / "verify.exit", 0)
    path = joint / tag / "analysis.json" if split == "r2r" else folder / f"analysis-{split}.json"
    totals = dict(n=3, available=2, success=1, misrank=1, unattached=1)
    labels = {"a": "success", "b": "misrank", "c": "unattached"}
    audit.write(path, {"episodes": labels, "counts": {"all": {
        **totals, "won": 1, "lost": 0, "no_hit->success": 1}}})
    rows = {"a": dict(status="STOP", success=True), "b": dict(status="STOP", success=False),
            "c": dict(status="NO_ATTACHMENT", success=False)}
    monkeypatch.setattr(audit, "old_runs", lambda *_: rows)
    output = tmp_path / "control.json"
    assert audit.recorded_reference(folder, output, split) == totals
    assert audit.read(output)["episodes"] == labels

    rows["a"]["success"], rows["b"]["success"] = False, True
    with pytest.raises(ValueError, match="outcome"):
        audit.recorded_reference(folder, output, split)
    del rows["c"]
    with pytest.raises(ValueError, match="episode"):
        audit.recorded_reference(folder, output, split)
    audit.write(tmp_path / "verify.exit", 1)
    with pytest.raises(ValueError, match="not verified"):
        audit.recorded_reference(folder, output, split)
