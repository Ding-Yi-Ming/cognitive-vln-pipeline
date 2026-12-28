"""Regressions for changing training at a completed epoch and for recovery targets."""
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_recovery_matches_ordered_labels_including_ties_and_backtracking():
    from keypoint_feedback import correction, recovery_columns
    from keypoint_paths import PointIndex, teaching_plan

    links = {i: {} for i in (1, 3, 6, 9, 13, 18)}
    for a, b in [(1, 3), (1, 6), (3, 9), (6, 9), (9, 13), (13, 3)]:
        links[a][b] = links[b][a] = SimpleNamespace(length=1.)
    links[6][13] = SimpleNamespace(length=5.)
    graph = SimpleNamespace(links=links)
    index = PointIndex(graph)
    for path in [(1, 6, 9, 3, 9, 13), (1, 6, 13), (13, 3, 1, 3, 9)]:
        route = teaching_plan(graph, path)[0]
        for node in links:
            if node == route[-1]:
                continue
            for cursor in range(len(route)):
                for budget in range(10):
                    gold = correction(graph, index, route, cursor, node, budget)
                    expected = None if gold is None else [index.column[q] for q in gold[0][1:gold[1][0]+1]]
                    assert recovery_columns(index, route, cursor, node, budget) == expected


def test_parallel_distances_keep_directed_reachability_and_hop_limits():
    from keypoint_paths import PointIndex

    # Cross a parallel block boundary, with zero-length arcs and isolated roots.
    n = 520
    edges = {i: {i+1: SimpleNamespace(length=1.)} for i in range(n-1)}
    edges[n-1] = {}
    edges[1][3] = SimpleNamespace(length=10.)
    edges[3][4].length = 0.
    index = PointIndex(SimpleNamespace(links=edges))
    meters, hops = index.distances()
    assert meters.dtype == np.float32 and hops.dtype == np.uint8
    assert meters[0,4] == 3 and hops[0,4] == 3
    assert meters[1,3] == 2 and hops[1,3] == 1
    assert np.isinf(meters[517,1]) and hops[517,1] == 255
    assert hops[10,264] == 254 and hops[10,265] == hops[10,519] == 255
    for i in (0, 1, 3, 510, 511, 512, 519):
        np.testing.assert_array_equal(meters[i], index.tree(i)[0])


def test_feedback_only_for_audited_natural_sources():
    from keypoint_feedback import feedback_source
    for prefix in ("", "rewrite/"):
        assert feedback_source(prefix + "5") == "r2r"
        assert feedback_source(prefix + "rxr/345") == "rxr"
    for invalid in ("geometry/1", "scale/2", "heldout/6", "rxr/validation/1"):
        with pytest.raises(ValueError):
            feedback_source(invalid)


@pytest.mark.parametrize("phase", ["r2r", "joint"])
def test_update_uses_same_weights_moments_schedule_and_rng(tmp_path, monkeypatch, phase):
    import keypoint_epoch as e
    import train_k4 as k

    tag = phase + "-01"
    code = tmp_path / "epoch-updates" / tag / "code"
    folder = code.parent
    code.mkdir(parents=True)
    (code / "keypoint_epoch.py").touch()
    (code / "worker.py").touch()
    k.write(folder / "change.json", {"revision": "rev", "after": tag})
    (folder / "revision.txt").write_text("rev")
    monkeypatch.setattr(e.sys, "argv", ["worker.py", str(tmp_path)])
    calls = []
    monkeypatch.setattr(e.os, "execve", lambda *args: calls.append(args))
    monkeypatch.delenv("VLN_AFTER_EPOCH", raising=False)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.tensor([17]))
    cuda = []
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state: cuda.append(state.item()))
    score = dict(split="val_unseen", episodes=1839, success=900/1839, spl=.3, ndtw=.5,
                 counts={"success":900})
    row = dict(phase=phase, tag=tag, training={"steps":1}, r2r=score)
    k.record(tmp_path, "epochs.jsonl", row)
    config = dict(model={}, history={}, candidates={}, policy={}, map_architecture={}, training={})
    for root in (tmp_path, folder):
        (root / "data").mkdir()
        k.write(root / "data/config.json", config)
        for name in ("english-original", "english", "anchor-routes"):
            k.write(root / (name+".json"), {})
    for stage in ("fit", "r2r"):
        k.write(tmp_path / f"{stage}-{tag}.exit", 0)
    if phase == "joint":
        from keypoint_mixed_data import GEMINI_CYCLE
        supplement = gemini_example(tmp_path, tmp_path)
        approved = e.gemini_manifest(supplement, tmp_path)
        (folder / "gemini.path").write_text(str(supplement))
        k.write(folder / "gemini.json", approved)
        config["training"]["gemini"] = dict(approved, cycle=GEMINI_CYCLE)
        k.write(folder / "data/config.json", config)
    (tmp_path / tag).mkdir()

    def model():
        net = torch.nn.Module()
        net.navigation = torch.nn.Linear(3, 2)
        net.front = torch.nn.Linear(3, 3)
        return net, torch.nn.Linear(4, 3)

    rates = dict(front_lr=.01, map_lr=.001, navigation_lr=.002)
    net, maps = model()
    opt, lr = k.optimizer(net, maps, rates, 10)
    sum(p.sum() for g in opt.param_groups for p in g["params"]).backward()
    opt.step()
    lr.step()
    k.save(tmp_path / tag / "weights.pt", dict(tag=tag, policy=net.state_dict(), map=maps.state_dict()))
    k.save(tmp_path / "optimizer.pt", dict(tag=tag, optimizer=opt.state_dict(), schedule=lr.state_dict()))
    e.apply_if_ready(tmp_path, tag, net, maps, opt)
    expected = random.random(), np.random.rand(), torch.rand(1).item()
    assert len(calls) == 1 and calls[0][1][1] == str(code / "worker.py")
    monkeypatch.setenv("VLN_AFTER_EPOCH", calls[0][2]["VLN_AFTER_EPOCH"])
    monkeypatch.setattr(e, "__file__", str(code / "keypoint_epoch.py"))
    assert e.setup_root(tmp_path) == folder
    e.apply_if_ready(tmp_path, tag, net, maps, opt)
    assert len(calls) == 1
    n, m = model()
    rows, new_opt, new_lr = e.resume_epoch(tmp_path, folder, n, m, rates, 10)
    status = k.read(tmp_path / "r2r-status.json")
    assert status == k.read(folder / "resumed.json")["validation"]
    assert status["patience"] == 5 and status["stale"] == 0 and not status["stop"]
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected
    assert rows == [row] and cuda == [17]
    assert new_lr.last_epoch == 1 and new_lr.get_last_lr() == lr.get_last_lr()
    for old, new in zip(opt.param_groups, new_opt.param_groups, strict=True):
        for a, b in zip(old["params"], new["params"], strict=True):
            assert torch.equal(a, b)
            assert torch.equal(opt.state[a]["exp_avg"], new_opt.state[b]["exp_avg"])
    if phase == "joint":
        k.write(folder / "gemini.json", {})
        with pytest.raises(ValueError, match="changed after staging"):
            e.resume_epoch(tmp_path, folder, n, m, rates, 10)
        (folder / "gemini.path").unlink()
        with pytest.raises(ValueError, match="explicitly staged"):
            e.resume_epoch(tmp_path, folder, n, m, rates, 10)
    k.write(folder / "english.json", {"unexpected": True})
    with pytest.raises(ValueError, match="manifest"):
        e.resume_epoch(tmp_path, folder, n, m, rates, 10)


def gemini_example(out, work):
    base = work / "base"
    corpus = work / "verified"
    (out / "expanded.path").write_text(str(base))
    for root in (base, corpus):
        (root / "data/words").mkdir(parents=True)
        (root / "data/words/metadata.json").write_text(json.dumps(
            dict(count=12, repo="frozen", revision="rev", weights="fixed")))
    coverage = dict(counts=dict(gemini=12), base=str(base), split="train", new_buildings=0)
    (corpus / "commands.json").write_text("[]")
    (corpus / "coverage.json").write_text(json.dumps(coverage))
    (corpus / "verified.json").write_text(json.dumps(dict(coverage=coverage, totals=dict(gemini=12))))
    return corpus


def test_staged_code_stays_fixed_and_does_not_overwrite_the_next_epoch(tmp_path, monkeypatch):
    import subprocess
    import keypoint_epoch as e

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    worker = scripts / "train_k4.py"
    worker.write_text("x = 1\n")
    (scripts / "keypoint_paths.cpp").write_text("// source\n")
    git("add", "scripts")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "setup")
    monkeypatch.setattr(e, "__file__", str(scripts / "keypoint_epoch.py"))
    out = tmp_path / "run"
    (out / "r2r-01").mkdir(parents=True)
    worker.write_text("x = 2\n")
    with pytest.raises(ValueError, match="Commit"):
        e.prepare_update(out, "r2r-01", "test")
    worker.write_text("x = 1\n")
    staged = e.prepare_update(out, "r2r-01", "test")
    assert json.loads((staged / "change.json").read_text())["reason"] == "test"
    worker.write_text("x = 3\n")
    assert (staged / "code/train_k4.py").read_text() == "x = 1\n"
    assert (staged / "code/keypoint_paths.cpp").read_text() == "// source\n"
    (out / "r2r-02").mkdir()
    with pytest.raises(ValueError, match="already started"):
        e.prepare_update(out, "r2r-01", "too late")
    worker.write_text("x = 1\n")
    (out / "expanded.path").touch()
    (out / "joint-04").mkdir()
    control = e.prepare_update(out, "joint-04", "control complete", finish=True)
    assert (control / "finish-after-validation").is_file()
    assert json.loads((control / "change.json").read_text())["finish"]
    supplement = gemini_example(out, tmp_path)
    (out / "data").mkdir()
    (out / "data/config.json").write_text(json.dumps(dict(training=dict(gemini={"directory":"old"}))))
    (out / "joint-05").mkdir()
    approval = e.prepare_update(out, "joint-05", "more training routes", gemini=supplement)
    (approval / "resumed.json").touch()
    (out / "joint-06").mkdir()
    updated = e.prepare_update(out, "joint-06", "code only")
    assert (updated / "gemini.path").read_text().strip() == str(supplement)
    assert (approval / "gemini.json").read_bytes() == (updated / "gemini.json").read_bytes()
    report = json.loads((supplement / "verified.json").read_text())
    report["coverage"]["split"] = "val_seen"
    (supplement / "verified.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="training-only"):
        e.gemini_manifest(supplement, out)
