"""Conventional path execution and sparse, order-preserving point supervision."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def kp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import keypoint_paths

    return keypoint_paths


def graph(n, edges):
    links = {u: {} for u in range(n)}
    xyz = np.array([[float(i), 0.0, 0.0] for i in range(n)], dtype=np.float32)
    for u, v, w in edges:
        links[u][v] = SimpleNamespace(length=w, path=[xyz[u].tolist(), xyz[v].tolist()])
    return SimpleNamespace(
        links=links,
        edge=lambda u, v: links[u][v],
        xyz=xyz,
        ids=[str(i) for i in range(n)],
    )


def test_expanded_training_sample_preserves_originals_and_building_split(kp):
    from keypoint_train_probes import expanded_manifest

    info = {
        "train": ["a", "b", "c"],
        "unseen": ["v"],
        "diagnostic": {"rxr": [["a", "rxr/0"]], "r2r": [["a", "0"]]},
    }
    roster = {
        "online": [
            [source, scene, f"{prefix}{i}"]
            for source, prefix in (("rxr", "rxr/"), ("r2r", ""))
            for i, scene in enumerate(("a", "a", "b", "b", "c", "c", "v"))
        ]
    }
    result = expanded_manifest(info, roster, 5)
    assert result == expanded_manifest(info, roster, 5)
    assert info["diagnostic"]["rxr"] == [["a", "rxr/0"]]
    for source, samples in result["diagnostic"].items():
        assert len(samples) == len(set(map(tuple, samples))) == 5
        assert samples[0] == ("a", "rxr/0" if source == "rxr" else "0")
        assert {scene for scene, _ in samples} == {"a", "b", "c"}
    with pytest.raises(ValueError, match="available pool"):
        expanded_manifest(info, roster, 7)
    with pytest.raises(ValueError, match="cover buildings"):
        expanded_manifest(info, roster, 1)


@pytest.mark.parametrize("reuse_r2r", [False, True])
@pytest.mark.parametrize("reuse_partial", [False, True])
def test_training_probes_reuse_originals_and_infer_only_missing(kp, monkeypatch, tmp_path, reuse_r2r, reuse_partial):
    import json
    import train_k4

    g = graph(1, [])
    memory = SimpleNamespace(ids=g.ids)
    calls = []
    waits = []
    sources = {
        src: [SimpleNamespace(eid=f"{prefix}{i}", node=0) for i in range(1024)]
        for src, prefix in (("rxr", "rxr/"), ("r2r", ""))
    }
    pools = [SimpleNamespace(starts={"a": rows}) for rows in sources.values()]

    def row(eid):
        return {"scene": "a", "episode": eid, "nodes": ["0"], "path": [[0, 0, 0]], "status": "STOP", "length_m": 0.0}

    reference = tmp_path / "original.jsonl"
    original = sources["rxr"][:256] + (sources["r2r"][:256] if reuse_r2r else [])
    reference.write_text("".join(json.dumps(row(s.eid)) + "\n" for s in original))
    reuse_paths = [reference]
    retained = {s.eid for s in original}
    if reuse_partial:
        partial = tmp_path / "partial.jsonl"
        saved = sources["rxr"][:300] + sources["r2r"][:128]
        partial.write_text("".join(json.dumps(row(s.eid)) + "\n" for s in saved))
        reuse_paths.append(partial)
        retained.update(s.eid for s in saved)

    class Maps:
        memories = {"a": memory}
        graphs = {"a": g}

        def __call__(self, base):
            return base

    def navigate(net, encoded, graph, starts, budget, wait=None):
        assert graph is g and budget == 117
        if wait is not None:
            wait()
        calls.extend(s.eid for s in starts)
        return [row(s.eid) for s in starts]

    def measure(command, check):
        assert check and command[2] == "measure"
        dest = Path(command[3])
        rows = [json.loads(s) for s in (dest / "paths.jsonl").read_text().splitlines()]
        assert len(rows) == len({(r["scene"], r["episode"]) for r in rows}) == 2048
        result = {src: {"n": sum(r["episode"].startswith("rxr/") == (src == "rxr") for r in rows), "success": 0.5} for src in sources}
        (dest / "result.json").write_text(json.dumps(result))

    monkeypatch.setattr(train_k4, "navigate", navigate)
    monkeypatch.setattr(train_k4.subprocess, "run", measure)
    net = SimpleNamespace(encode=lambda m: SimpleNamespace(memory=m))
    dest = tmp_path / "merged"
    result = train_k4.probes({"data": {"simulator": "python"}, "run": str(tmp_path)}, net, Maps(), pools, dest, reuse_paths=reuse_paths, wait=lambda: waits.append(True))
    assert {src: r["n"] for src, r in result.items()} == {"rxr": 1024, "r2r": 1024}
    assert not set(calls).intersection(retained)
    assert len(calls) == 2048 - len(retained)
    counts = json.loads((dest / "evaluation-counts.json").read_text())
    rxr_reused = 300 if reuse_partial else 256
    r2r_reused = 256 if reuse_r2r else (128 if reuse_partial else 0)
    assert counts["rxr"] == {"reused": rxr_reused, "inferred": 1024 - rxr_reused}
    assert counts["r2r"] == {"reused": r2r_reused, "inferred": 1024 - r2r_reused}
    assert waits


@pytest.mark.parametrize("problem", ["duplicate", "unknown", "wrong_start"])
def test_training_probes_reject_invalid_reused_paths(kp, tmp_path, problem):
    import json
    import train_k4

    row = {"scene": "a", "episode": "rxr/0", "nodes": ["0"]}
    if problem == "unknown":
        row["episode"] = "rxr/9"
    if problem == "wrong_start":
        row["nodes"] = ["1"]
    path = tmp_path / "paths.jsonl"
    path.write_text(json.dumps(row) + "\n" + (json.dumps(row) + "\n" if problem == "duplicate" else ""))
    maps = SimpleNamespace(memories={"a": SimpleNamespace(ids=["0"])})
    pools = [SimpleNamespace(starts={"a": [SimpleNamespace(eid="rxr/0", node=0)]})]
    with pytest.raises(ValueError, match="reused|Reused"):
        train_k4.probes({}, None, maps, pools, tmp_path / "output", reuse_paths=[path])


def test_training_window_waits_until_fit_finishes(kp, monkeypatch, tmp_path):
    import keypoint_train_probes as probes

    (tmp_path / "rxr-01").mkdir()
    checks = []

    def finish(delay):
        checks.append(delay)
        (tmp_path / "fit-rxr-01.exit").write_text("0")

    monkeypatch.setattr(probes.time, "sleep", finish)
    assert probes.wait_for_training_window(tmp_path) >= 0
    assert checks == [1]
    assert probes.wait_for_training_window(tmp_path) == 0
    (tmp_path / "rxr-02").mkdir()
    (tmp_path / "fit-rxr-02.exit").write_text("1")
    with pytest.raises(RuntimeError, match="stage rxr-02 failed"):
        probes.wait_for_training_window(tmp_path)


def test_training_window_respects_pause_and_terminal_failure(kp, monkeypatch, tmp_path):
    import keypoint_train_probes as probes

    pause = tmp_path / "user-paused.json"
    pause.write_text("{}")
    monkeypatch.setattr(probes.time, "sleep", lambda _: pytest.fail("waited while paused"))
    with pytest.raises(SystemExit) as exc:
        probes.wait_for_training_window(tmp_path)
    assert exc.value.code == 75 and pause.exists()
    with pytest.raises(SystemExit):
        probes.run(tmp_path, tmp_path / "probe", 1024)
    assert not (tmp_path / "probe").exists()
    pause.unlink()
    (tmp_path / "runner.exit").write_text("0")
    assert probes.wait_for_training_window(tmp_path) == 0
    (tmp_path / "runner.exit").write_text("143")
    with pytest.raises(RuntimeError, match="runner failed with 143"):
        probes.wait_for_training_window(tmp_path)


def test_completed_probes_resume_and_recover_saved_result(kp, tmp_path):
    import json
    from keypoint_train_probes import completed_tags

    run = tmp_path / "run"
    dest = tmp_path / "probes"
    run.mkdir()
    dest.mkdir()
    result = {src: {"n": 1024, "success": 0.5} for src in ("rxr", "r2r")}
    for tag in ("rxr-01", "rxr-02"):
        (run / tag).mkdir()
        (dest / tag).mkdir()
        (dest / f"{tag}.exit").write_text("0")
        (dest / tag / "result.json").write_text(json.dumps(result))
    (dest / "epochs.jsonl").write_text(json.dumps({"tag": "rxr-01", "training_probe": result}) + "\n")
    assert completed_tags(run, dest, 1024) == {"rxr-01", "rxr-02"}
    before = (dest / "epochs.jsonl").read_text()
    assert completed_tags(run, dest, 1024) == {"rxr-01", "rxr-02"}
    assert (dest / "epochs.jsonl").read_text() == before


@pytest.mark.parametrize("last_probe_code", [None, 0, 1])
def test_probe_queue_drains_epochs_created_during_assessment(kp, monkeypatch, tmp_path, last_probe_code):
    import json
    import keypoint_train_probes as probes

    run = tmp_path / "run"
    dest = tmp_path / "probes"
    features = tmp_path / "features"
    run.mkdir()
    (features / "data").mkdir(parents=True)
    (run / "english.json").write_text(json.dumps({"diagnostic": {"rxr": [], "r2r": []}}))
    (run / "rxr-01").mkdir()
    (run / "fit-rxr-01.exit").write_text("0")
    (run / "probes-rxr-01.exit").write_text("0")
    result = {src: {"n": 1024, "success": 0.5} for src in ("rxr", "r2r")}
    counts = {src: {"reused": 256, "inferred": 768} for src in result}
    calls = []

    def read(path):
        return json.loads(path.read_text()) if path.exists() else {}

    def assess(c, net, maps, pools, output, reuse_paths, wait):
        wait()
        calls.append(output.name)
        output.mkdir()
        (output / "evaluation-counts.json").write_text(json.dumps(counts))
        if output.name == "rxr-01":
            (run / "rxr-02").mkdir()
            (run / "fit-rxr-02.exit").write_text("0")
            if last_probe_code is not None:
                (run / "probes-rxr-02.exit").write_text(str(last_probe_code))
            (run / "runner.exit").write_text("0")
        return result

    model = SimpleNamespace(eval=lambda: None)
    monkeypatch.setattr(probes, "read", read)
    monkeypatch.setattr(probes, "expanded_manifest", lambda info, roster, samples: info)
    monkeypatch.setattr(probes, "original_paths", lambda *args: tmp_path / "original.jsonl")
    monkeypatch.setattr(probes, "load_training", lambda *args: {})
    monkeypatch.setattr(probes.train_k4, "FOLDER", features)
    monkeypatch.setattr(probes.train_k4, "seed_all", lambda *args: None)
    monkeypatch.setattr(probes.train_k4, "initialize", lambda *args: (model, model, {}))
    monkeypatch.setattr(probes.train_k4, "restore", lambda *args: None)
    monkeypatch.setattr(probes.train_k4, "probes", assess)
    monkeypatch.setattr(probes.time, "sleep", lambda *args: None)
    if last_probe_code != 0:
        with pytest.raises(RuntimeError, match="original assessments"):
            probes.run(run, dest, 1024)
        assert calls == ["rxr-01"]
    else:
        probes.run(run, dest, 1024)
        assert calls == ["rxr-01", "rxr-02"]
        records = [json.loads(line) for line in (dest / "epochs.jsonl").read_text().splitlines()]
        assert [row["tag"] for row in records] == calls
        assert all((dest / f"{tag}.exit").read_text().strip() == "0" for tag in calls)


def test_partial_probe_paths_are_preserved_and_salvaged(kp, tmp_path):
    import json
    from keypoint_train_probes import preserve_partial

    path = tmp_path / "rxr-04"
    path.mkdir()
    text = json.dumps({"scene": "a", "episode": "rxr/1"}) + '\n{"scene":'
    (path / "paths.jsonl").write_text(text)
    (path / "other.json").write_text("{}")
    (valid,) = preserve_partial(tmp_path, "rxr-04")
    assert not path.exists()
    assert (valid.parent / "paths.jsonl").read_text() == text
    assert (valid.parent / "other.json").read_text() == "{}"
    assert json.loads(valid.read_text()) == {"scene": "a", "episode": "rxr/1"}


def test_r2r_only_manifest_and_expanded_result(kp, tmp_path):
    import json
    from keypoint_train_probes import expanded_manifest, original_paths, validate_result, assessment_row, completed_tags

    info = {"train": ["a", "b"], "unseen": ["v"], "diagnostic": {"r2r": [["a", "0"]]}}
    roster = {"online": [["r2r", "a", "0"], ["r2r", "a", "1"], ["r2r", "b", "2"], ["rxr", "b", "rxr/0"]]}
    expanded = expanded_manifest(info, roster, 3)
    assert set(expanded["diagnostic"]) == {"r2r"}
    assert {scene for scene, _ in expanded["diagnostic"]["r2r"]} == {"a", "b"}
    run = tmp_path / "run"
    dest = tmp_path / "expanded"
    original = run / "r2r-01/train"
    original.mkdir(parents=True)
    (original / "paths.jsonl").write_text(json.dumps({"scene": "a", "episode": "0"}) + "\n")
    assert original_paths(run, "r2r-01", info) == original / "paths.jsonl"
    result = {"r2r": {"n": 1024, "success": 0.5}}
    validate_result(result, 1024, ("r2r",))
    with pytest.raises(ValueError, match="Incomplete"):
        validate_result({**result, "rxr": result["r2r"]}, 1024, ("r2r",))
    row = assessment_row(run, "r2r-01", result, 1, 0, None, ("r2r",))
    assert row["training_sources"] == ["r2r"]
    assert row["training_probe"]["r2r"]["success_count"] == 512
    (dest / "r2r-01").mkdir(parents=True)
    (dest / "r2r-01.exit").write_text("0")
    (dest / "r2r-01/result.json").write_text(json.dumps(result))
    assert completed_tags(run, dest, 1024, ("r2r",)) == {"r2r-01"}


def test_r2r_only_training_pool_excludes_rxr(kp, monkeypatch, tmp_path):
    import rxr_scratch_batches as batches

    def segment(eid):
        return SimpleNamespace(eid=eid, scene="a", words=torch.zeros(2, 768), events=[(None, 0)], samples=[{"t": 0, "label": {"stop": True}}])

    segments = {eid: segment(eid) for eid in ("0", "1", "rxr/0")}
    monkeypatch.setattr(batches, "scene_records", lambda *args: [
        (seg, {"nodes":[0], "first_stop":0}, eid=="0") for eid,seg in segments.items()
    ])
    monkeypatch.setattr(batches, "jobs", lambda scene: [(src, {"id": eid, "scene": "a", "trajectory": 5}) for src, eid in (("r2r", "0"), ("rxr", "rxr/0"), ("r2r", "1"))])
    ref = tmp_path / "references.json"
    ref.touch()
    monkeypatch.setattr(batches, "REFERENCES", ref)
    proof = {i: {"nodes": [0], "alternative": None} for i in segments}
    monkeypatch.setattr(batches, "route_regions", lambda *args: [()])
    monkeypatch.setattr(batches, "read", lambda p: {"a": proof} if p == ref else
                        {"counts": {"r2r": {"demos": 2, "steps": 2}}})
    monkeypatch.setattr(batches, "prepare", lambda seg, graph, cache, nodes, reference, alternative: SimpleNamespace(scene=seg.scene, eid=seg.eid, words=seg.words, samples=seg.samples, cost=[0], terminal_start=0, route=nodes))
    from cognitive_vln.map_policy.geometry_graph import GeometryGraph
    monkeypatch.setattr(GeometryGraph, "load", lambda *args: object())
    monkeypatch.setattr(batches, "POOL", tmp_path)
    segments["0"].samples[0]["start"] = 0
    manifest = {"train": ["a"], "diagnostic": {"r2r": [["a", "0"]]}, "languages": {"r2r-en": {"instructions": 2}, "rxr-en": {"instructions": 1}}}
    original_jobs = batches.jobs
    monkeypatch.setattr(batches, "jobs", lambda scene: [(src, dict(e, rotation=[0, 0, 0, 1], start=[0,0,0], goal=[0,0,0])) for src, e in original_jobs(scene)])
    pools = batches.load_training(tmp_path, manifest, {})
    assert set(pools) == {"r2r"}
    assert set(pools["r2r"].demos) == set(pools["r2r"].texts) == {"0", "1"}


def test_pause_precedes_preflight_and_dependency_wait(kp, tmp_path):
    import train_k4
    import keypoint_controls
    import keypoint_intent
    from keypoint_joint_review import await_verified

    (tmp_path / "user-paused.json").write_text("{}")
    with pytest.raises(SystemExit) as exc:
        train_k4.run(tmp_path, 1, None, None)
    assert exc.value.code == 75 and not (tmp_path / "preflight.exit").exists()
    with pytest.raises(SystemExit):
        keypoint_controls.run(None, tmp_path)
    with pytest.raises(SystemExit):
        keypoint_intent.run(tmp_path, tmp_path)
    with pytest.raises(SystemExit):
        await_verified([tmp_path])
    with pytest.raises(SystemExit):
        await_verified([tmp_path / "dependency"], tmp_path)


def test_stage_wait_handles_success_failure_pause_and_missing_exit(kp, tmp_path):
    import keypoint_wait

    marker = tmp_path / "runner.exit"
    marker.write_text("0")
    pause = tmp_path / "user-paused.json"
    pause.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        keypoint_wait.wait(tmp_path, ["runner.exit"], [999999999])
    assert exc.value.code == 75 and pause.exists()
    pause.unlink()
    keypoint_wait.wait(tmp_path, ["runner.exit"], [999999999])
    marker.write_text("1")
    with pytest.raises(RuntimeError, match="failed with 1"):
        keypoint_wait.wait(tmp_path, ["runner.exit"], [999999999])
    marker.unlink()
    with pytest.raises(RuntimeError, match="exited without"):
        keypoint_wait.wait(tmp_path, ["runner.exit"], [999999999])
    with pytest.raises(ValueError, match="filenames"):
        keypoint_wait.wait(tmp_path, ["../runner.exit"], [1])


def test_r2r_selection_requires_both_complete_validation_sets(kp):
    from train_k4 import select_r2r

    def row(epoch, count):
        return {"tag": f"r2r-{epoch:02d}", "phase": "r2r", "val_seen": {"episodes":778, "success":1-count/1839}, "r2r": {"split": "val_unseen", "episodes": 1839, "counts": {"success": count}, "success": count / 1839, "spl": 0.1, "ndtw": 0.2}}

    rows = [row(1, 735), row(2, 552)]
    for r in rows:
        r["rxr"] = {"n": 3669, "counts": {"success": 900}, "sr": 900 / 3669, "spl": 0.2, "ndtw": 0.4}
    rows[1]["rxr"]["n"] = 3668
    with pytest.raises(ValueError):
        select_r2r(rows)
    rows[1]["rxr"]["n"] = 3669
    result = select_r2r(rows)
    assert result["best_r2r"] is rows[0] and result["final"] is rows[1]
    assert set(result) == {"best_r2r", "final"}
    rows[1]["val_seen"]["episodes"] = 777
    with pytest.raises(ValueError, match="complete"):
        select_r2r(rows)
    rows[1]["val_seen"]["episodes"] = 778
    rows[1]["r2r"]["episodes"] = 1
    with pytest.raises(ValueError, match="complete"):
        select_r2r(rows)


def test_epoch_records_exact_closed_loop_training_count(kp, monkeypatch, tmp_path):
    import json
    import train_k4

    dest = tmp_path / "r2r-01"
    dest.mkdir()
    (dest / "fit.json").write_text("{}")
    r2r = {"split": "val_unseen", "episodes": 1839, "counts": {"success": 900}, "success": 900 / 1839, "spl": 0.1, "ndtw": 0.2}
    ev = SimpleNamespace(run=lambda *args: r2r)
    monkeypatch.setattr(train_k4, "plan_statistics", lambda *args: {"episodes": 1839})

    def probes(c, net, maps, pools, output):
        output.mkdir()
        k = {"r2r": 512, "rxr": 321}
        (output / "metrics.json").write_text(json.dumps({
            src: {str(i): {"success": i < n} for i in range(1024)} for src, n in k.items()
        }))
        return {src: {"n": 1024, "success": n / 1024} for src, n in k.items()}

    rxr = {"n": 3669, "counts": {"success": 629}, "sr": 629 / 3669, "spl": 0.12, "ndtw": 0.4}
    monkeypatch.setattr(train_k4.c8_rxr_validation, "validate", lambda *args: {"all": rxr})
    monkeypatch.setattr(train_k4, "probes", probes)
    model = SimpleNamespace(eval=lambda: None)
    rows = []
    seen = {"episodes": 778, "split": "val_seen", "counts": {"success":300}}
    seen_ev = SimpleNamespace(run=lambda *args: seen)
    train_k4.evaluate_epoch(tmp_path, {}, model, model, ev, seen_ev, {"r2r": None, "rxr": None}, rows, "r2r-01")
    assert rows[0]["val_seen"] == seen
    assert rows[0]["rxr"] == rxr
    assert rows[0]["train_probe"]["rxr"]["success_count"] == 321
    assert rows[0]["train_probe"]["r2r"] == {"n": 1024, "success": 0.5, "success_count": 512}
    assert json.loads((tmp_path / "best.json").read_text())["r2r"]["counts"]["success"] == 900
    assert (tmp_path / "probes-r2r-01.exit").read_text().strip() == "0"


def test_long_hallway_and_required_turn(kp):
    g = graph(13, [(i, i + 1, 1.0) for i in range(12)] + [(0, 9, 2.0)])
    route = tuple(range(13))
    _, end, cost = kp.teaching_plan(g, route)
    assert end[0] == 8 and end[1] == 12
    assert cost[0] == 2
    assert kp.shortest_path(g, 0, 12) == ([9, 10, 11, 12], 5.0)
    # Exact equivalence, including all tied choices that save a decision.
    for i in range(12):
        for j in range(i + 1, 13):
            path, _ = kp.shortest_path(g, i, j)
            assert (path == list(route[i + 1 : j + 1])) == (j <= end[i])


def test_nonshortest_edge_replayed_and_uturn(kp):
    g = graph(4, [(0, 1, 4), (0, 2, 1), (2, 1, 1), (1, 2, 1), (2, 3, 1)])
    route, end, cost = kp.teaching_plan(g, (0, 1, 2, 3))
    assert route == (0, 2, 1, 2, 3)
    assert end == [2, 2, 4, 4] and cost[0] == 2
    with pytest.raises(ValueError):
        kp.shortest_path(g, 3, 2)
    with pytest.raises(ValueError):
        kp.shortest_path(g, 2, 2)
    with pytest.raises(ValueError):
        kp.teaching_plan(g, (3, 1))
    assert kp.teaching_plan(g, (3,)) == ((3,), [], [0])


def test_directed_reachability_includes_unassigned_geometry(kp):
    g = graph(
        7,
        [
            (0, 1, 1),
            (1, 0, 1),
            (1, 2, 1),
            (2, 1, 1),
            (0, 3, 1),
            (3, 4, 1),
            (4, 3, 1),
            (4, 5, 1),
        ],
    )
    d = kp.PointIndex(g)
    assert sorted(d.rows.tolist()) == list(range(7))
    for u, moves in enumerate(
        (
            {1, 2, 3, 4, 5},
            {0, 2, 3, 4, 5},
            {0, 1, 3, 4, 5},
            {4, 5},
            {3, 5},
            set(),
            set(),
        )
    ):
        reachable = d.accessible([u])
        assert set(d.rows[reachable[0]]) == moves | {u}


def test_index_paths_match_reference_on_directed_ties_and_sparse_ids(kp):
    # Insert the higher-ID branch first. Equal costs must still pick node 2.
    g = graph(9, [(0, 6, .1), (0, 2, .1), (6, 5, .2), (2, 5, .2),
                  (0, 5, 1.), (5, 6, .15), (5, 7, .25), (7, 0, .125)])
    for missing in (1, 3, 4):
        del g.links[missing]
    index = kp.PointIndex(g)
    assert index.path(0, 7) == [2, 5, 7]
    for u in g.links:
        distance, first, parent = index.tree(u)
        for v in g.links:
            j = index.column[v]
            if u == v or not np.isfinite(distance[j]):
                with pytest.raises(ValueError):
                    index.path(u, v)
                with pytest.raises(ValueError):
                    kp.shortest_path(g, u, v)
                continue
            path, cost = kp.shortest_path(g, u, v)
            assert index.path(u, v) == path
            assert distance[j] == np.float32(cost)
            assert index.rows[first[j]] == path[0]
            assert index.rows[parent[j]] == ([u] + path)[-2]


def test_full_map_point_scoring_and_gradients(kp):
    from keypoint_policy import point_logits
    from keypoint_search import search

    n = 6699
    g = graph(n, [(i, (i + 1) % n, 1.0) for i in range(n)])
    index = kp.PointIndex(g)
    rows = torch.as_tensor(index.rows)
    assert index.column[n - 1] == n - 1
    x = torch.ones(1, 2, 1, requires_grad=True)
    keys = torch.zeros(1, n, 1)
    keys[0, -1, 0] = 1
    keys[0, 0, 0] = 2
    keys.requires_grad_()
    y = point_logits(x, keys, torch.tensor(index.accessible([0])), rows, rows[:1])
    assert y.shape == (1, 2, n)
    assert y[0, 0, 0].isneginf() and y[0, 1, 0] == 2
    assert y[0, 0].softmax(0)[-1].item() == pytest.approx(np.e / (n - 2 + np.e))
    (plan,) = search(
        SimpleNamespace(
            encoded=SimpleNamespace(memory=SimpleNamespace(rows=rows)),
            length=torch.tensor([[0.0, 1.0]]),
            stop=torch.tensor([-0.5]),
            points=y[:, 0],
            scores=lambda origin, horizon: y[origin, horizon],
        )
    )
    assert plan.nodes == [n - 1, 0] and plan.scored == n - 1
    (-y[0, 0].log_softmax(0)[1]).backward()
    assert keys.grad[0, 0] == 0 and keys.grad[0, 1] < 0
    assert (keys.grad[0, 2:] > 0).all()


def test_boundary_labels_cover_points_and_only_causal_history(kp):
    from keypoint_supervision import (
        Demo,
        decisions,
        inputs,
        pose,
        segment_loss,
        targets,
    )

    g = graph(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
    route, end, cost = kp.teaching_plan(g, tuple(range(4)))
    q = [0.0, 0.0, 0.0, 1.0]
    d = Demo(
        "a",
        "x",
        torch.randn(2, 768),
        [(np.zeros(13), u) for u in route],
        [pose(i, 0, q, i, g.xyz[i].tolist(), q) for i in route],
        route,
        end,
        cost,
        len(route)-1,
    )
    seg = decisions(d, g)
    index = kp.PointIndex(g)
    memory = SimpleNamespace(
        index=index,
        rows=torch.as_tensor(index.rows),
        ids=g.ids,
        xyz=torch.tensor(g.xyz),
    )
    batch = inputs([seg], memory)
    t = targets([seg], memory, {d.eid: d})
    assert batch["step"].tolist() == [0, 3]
    assert batch["visits"].tolist() == [[1, 0, 0, 0], [1, 1, 1, 1]]
    assert batch["accessible"].tolist() == [[True] * 4, [False, False, False, True]]
    assert t["legal"].tolist() == [[1, 2, 3]] and t["efficient"].tolist() == [[3]]
    assert t["goal"].tolist() == [3, 3]
    assert t["length"].tolist() == [1, 0]
    assert batch["episode_sizes"] == [2]
    assert t["first_slots"].tolist() == [0]
    assert t["plan_origin"].tolist() == [0]
    scores = torch.zeros(1, 6, requires_grad=True)
    loss = segment_loss(scores.log_softmax(1), t["legal"]) + segment_loss(
        scores.log_softmax(1), t["efficient"]
    )
    loss.sum().backward()
    assert scores.grad[0, 3] < scores.grad[0, 1] < scores.grad[0, 4]


def test_early_arrival_preserves_optimal_goals_horizon_and_causal_inputs(kp):
    from keypoint_supervision import Demo, decisions, inputs, pose, targets, loss
    g = graph(5, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1)])
    route, end, cost = kp.teaching_plan(g, tuple(range(5)))
    q = [0., 0., 0., 1.]
    d = Demo("a", "x", torch.randn(2, 768), [(np.zeros(13), u) for u in route],
             [pose(i, 0, q, i, g.xyz[i].tolist(), q) for i in route],
             route, end, cost, 3)
    m = SimpleNamespace(index=kp.PointIndex(g), xyz=torch.tensor(g.xyz), rows=torch.arange(5))
    clean = decisions(d, g)
    seg = decisions(d, g, replan=True)
    assert [r["t"] for r in clean.samples] == [0, 4]
    assert [r["t"] for r in seg.samples] == [0, 1, 4]
    assert seg.samples[0]["options"] == clean.samples[0]["options"]
    x = inputs([seg], m)
    assert x["visits"][1].tolist() == [1, 1, 0, 0, 0]
    t = targets([seg], m, {"x":d}, stops={"x":{1, 2, 3, 4}})
    assert t["length"].tolist() == [1, 1, 0]
    assert t["efficient"].tolist() == [[4], [4]]
    assert t["terminal_start"] == [1] and d.terminal_start == 3
    assert t["stop_mask"].tolist() == [True, False, True]
    assert not {"goal", "length", "terminal_start", "stop_mask"} & x.keys()
    logits = torch.zeros(2, 5, requires_grad=True)
    y = SimpleNamespace(stop=torch.zeros(3, requires_grad=True), goal=torch.zeros(3, 5),
                        length=torch.zeros(3, 117), scores=lambda origin,horizon,*,width: logits)
    action, _, forecast, _ = loss(y, x, t)
    (action + forecast).sum().backward()
    assert y.stop.grad[0] > 0 and y.stop.grad[1] == 0 and y.stop.grad[2] < 0
    assert (logits.grad[:, 4] < 0).all() and torch.isfinite(logits.grad).all()


def test_low_level_traversal_and_budget(kp):
    from keypoint_rollout import execute

    from cognitive_vln.map_policy.rollout import initialize

    g = graph(12, [(i, i + 1, 1.0) for i in range(11)])
    start = SimpleNamespace(node=0, eid="a", rotation=[0.0, 0.0, 0.0, 1.0])
    index = kp.PointIndex(g)
    for budget in (7, 11):
        state, r = initialize(g, start)
        events, length = execute(g, index, state, r, 11, budget)
        assert length == 11 and len(events) == budget and r["length_m"] == budget
        assert [u for _, u in events] == list(range(1, budget + 1))
        assert len(r["nodes"]) == len(r["path"]) == budget + 1
        if budget == 7:
            assert r["status"] == "MOVE_LIMIT"
        else:
            assert r["status"] is None
            execute(g, index, state, r, None, budget)
            assert r["status"] == "STOP"


def test_ties_unreachable_and_binary_stop(kp):
    from keypoint_policy import point_logits
    from keypoint_search import search

    # Map row ids include non-geometric gaps. The last point has a large
    # score but is not reachable from the first three positions.
    rows = torch.tensor([1, 5, 9, 30])
    valid = torch.tensor(
        [[True, True, True, False]] * 3 + [[False, False, False, True]]
    )
    logits = point_logits(
        torch.ones(4, 1, 1),
        torch.tensor([0.0, 1.0, 1.0, 99.0]).reshape(1, 4, 1),
        valid,
        rows,
        rows,
    )
    y = SimpleNamespace(
        encoded=SimpleNamespace(memory=SimpleNamespace(rows=rows)),
        points=logits[:, 0],
        scores=lambda origin, horizon: logits[origin, horizon],
        length=torch.zeros(4, 1),
        stop=torch.tensor([-1.0, -1.0, 0.0, -1.0]),
    )
    first, second, stopped, isolated = search(y)
    assert first.nodes == [5] and first.finalists == [(5, 1.0), (9, 1.0)]
    assert second.nodes == [9] and second.scored == 2
    assert stopped.nodes == [] and stopped.scored == 2
    assert isolated.nodes == [] and isolated.scored == 0


def test_stop_only_loss_is_finite(kp):
    from keypoint_supervision import loss, targets

    index = kp.PointIndex(graph(1, []))
    m = SimpleNamespace(index=index, xyz=torch.zeros(1, 3))
    demo = SimpleNamespace(scene="a", route=(0,), cost=[0], end=[], terminal_start=0)
    segment = SimpleNamespace(eid="x", scene="a", samples=[{"node": 0, "t": 0, "options": []}])
    t = targets([segment], m, {"x": demo})
    y = SimpleNamespace(
        stop=torch.zeros(1, requires_grad=True),
        goal=torch.zeros(1, 1),
        length=torch.zeros(1, 1),
        points=torch.full((1, 1, 1), -torch.inf),
    )
    x = {"episode": torch.tensor([0]), "words": torch.ones(1, 1, 1)}
    action, goal, future, count = loss(y, x, t)
    assert action.item() == pytest.approx(np.log(2))
    assert goal.item() == future.item() == count.item() == 0
    action.sum().backward()
    assert y.stop.grad.item() < 0


def test_suffix_supervision_has_no_future_inputs(kp):
    from keypoint_supervision import inputs, pose, targets

    from cognitive_vln.map_policy.dataset import Segment

    g = graph(4, [(i, (i + 1) % 4, 1.0) for i in range(4)])
    index = kp.PointIndex(g)
    m = SimpleNamespace(
        ids=g.ids,
        index=index,
        rows=torch.as_tensor(index.rows),
        xyz=torch.tensor(g.xyz),
    )
    q = [0.0, 0.0, 0.0, 1.0]
    rows = [
        dict(
            pose(i, 0, q, i, g.xyz[i].tolist(), q),
            options=[(i + 1, True)] if i < 3 else [],
        )
        for i in range(4)
    ]
    s = Segment(
        "a", "x", torch.ones(1, 768), [(np.zeros(13), i) for i in range(4)], rows
    )
    demo = SimpleNamespace(scene="a", route=(0, 1, 2, 3), cost=[3, 2, 1, 0], end=[1, 2, 3], terminal_start=3)
    t = targets([s], m, {"x": demo})
    assert t["length"].tolist() == [3, 2, 1, 0]
    assert t["origin"].tolist() == [0, 0, 0, 1, 1, 2]
    assert t["horizon"].tolist() == [0, 1, 2, 0, 1, 0]
    assert t["legal"].flatten().tolist() == [1, 2, 3]
    x = inputs([s], m)
    assert x["visits"].tolist()[1] == [1, 1, 0, 0]
    assert "options" not in x and "goal" not in x and "horizon" not in x


def test_forecast_reaches_first_decision(kp):
    from keypoint_policy import Itinerary

    torch.manual_seed(3)
    plan = Itinerary(16, 8, 2, 0.0, 7)
    captured = []

    def save(module, args, output):
        output.retain_grad()
        captured.append(output)

    plan.feedback.register_forward_hook(save)
    state = torch.randn(1, 16)
    steps, length = plan(
        state,
        torch.randn(1, 3, 16),
        torch.ones(1, 3, dtype=torch.bool),
        torch.randn(1, 2, 8),
        torch.tensor([[True, True]]),
        torch.tensor([3]),
    )
    steps[0, 0, 0].backward()
    assert length[0, 3:].isneginf().all()
    assert captured[0].grad[0, 1:3].abs().sum() > 0
    assert captured[0].grad[0, 3:].abs().sum() == 0


def test_policy_called_only_at_keypoints(kp, monkeypatch):
    import keypoint_rollout

    g = graph(12, [(i, i + 1, 1.0) for i in range(11)])
    start = SimpleNamespace(
        node=0, eid="a", rotation=[0.0, 0.0, 0.0, 1.0], words=torch.randn(2, 768)
    )
    index = kp.PointIndex(g)
    m = SimpleNamespace(
        ids=g.ids,
        scene="a",
        xyz=torch.tensor(g.xyz),
        index=index,
        rows=torch.as_tensor(index.rows),
    )
    encoded = SimpleNamespace(memory=m)
    calls = []
    searches = []

    original_path = index.path

    def search(u, v):
        searches.append((u, v))
        misses = index.tree.cache_info().misses
        path = original_path(u, v)
        assert index.tree.cache_info().misses == misses
        assert path == kp.shortest_path(g, u, v)[0]
        return path

    monkeypatch.setattr(index, "path", search)

    class Net:
        training = False

        def __call__(self, enc, x, previous, memory):
            calls.append(x["anchors"][0].tolist())
            assert (previous is None) == (len(calls) == 1)
            assert (memory is None) == (len(calls) == 1)
            return SimpleNamespace(
                stop=torch.tensor([-2.0 if len(calls) == 1 else 2.0]),
                goal=torch.arange(len(index.rows), dtype=torch.float32)[None],
                memory=SimpleNamespace(select=lambda keep: keep),
                history=torch.ones(2, 1, 3),
            )

    from keypoint_search import Plan

    def choose(y):
        if len(calls) == 1:
            return [Plan([11, 11, 10, 11], [(11, -1.0)], 11)]
        return [Plan([], [], 0)]

    monkeypatch.setattr(keypoint_rollout, "search", choose)
    (run,) = keypoint_rollout.navigate(Net(), encoded, g, [start], 117)
    assert run["status"] == "STOP" and run["nodes"] == g.ids
    assert calls == [[0], list(range(1, 12))]
    assert searches == [(0, 11)]
    assert run["decisions"][0]["plan"] == ["11", "10", "11"]
    assert run["decisions"][0]["raw_plan"] == ["11", "11", "10", "11"]
    calls.clear()
    searches.clear()
    waits = []
    (repeated,) = keypoint_rollout.navigate(
        Net(), encoded, g, [start], 117, wait=lambda: waits.append(True), trace_goals=True
    )
    assert "goal_top5" not in run["decisions"][0]
    assert repeated["decisions"][0]["goal_top5"] == [g.ids[u] for u in index.rows[::-1][:5]]
    assert waits == [True, True]
    assert repeated["nodes"] == run["nodes"] and repeated["status"] == run["status"]


def test_trajectory_audit(kp, tmp_path):
    import gzip
    import json

    from keypoint_rollout import plan_statistics

    trace = tmp_path / "paths.jsonl.gz"
    move = {
        "edge_index": 0,
        "node": "a",
        "plan": ["c", "b"],
        "raw_plan": ["c", "c", "b"],
        "decision": "GO_TO",
        "selected": "c",
        "executed_edges": 2,
        "first_points_scored": 2631,
    }
    stop = {
        "edge_index": 2,
        "node": "c",
        "plan": [],
        "decision": "STOP",
        "executed_edges": 0,
    }
    with gzip.open(trace, "wt") as f:
        print(
            json.dumps(
                {"nodes": ["a", "b", "c"], "decisions": [move, stop], "status": "STOP"}
            ),
            file=f,
        )
        print(
            json.dumps({"nodes": [], "decisions": [], "status": "NO_ATTACHMENT"}),
            file=f,
        )
    stats = plan_statistics([trace])
    assert stats["moves"] == 1 and stats["episodes"] == 2
    assert stats["average_horizon"] == 2 and stats["average_points"] == 2631
    assert stats["consecutive_repeat_rate"] == pytest.approx(1 / 3)


def test_only_j2_reader_history_and_semantic_map_are_transferred(kp):
    from keypoint_policy import KeypointPolicy

    modules = {
        "maps": torch.nn.Linear(2, 3),
        "semantic": torch.nn.Linear(3, 4),
        "history": torch.nn.Linear(4, 5),
        "reader": torch.nn.Linear(5, 6),
    }
    navigation = torch.nn.Linear(6, 7)
    fresh = {k: v.clone() for k, v in navigation.state_dict().items()}
    model = SimpleNamespace(**modules, navigation=navigation)
    old = {}
    for name, layer in modules.items():
        prefix = "joint.map" if name == "semantic" else name
        for key, value in layer.state_dict().items():
            old[f"{prefix}.{key}"] = torch.ones_like(value)
    for prefix in ("head.stop", "plan", "joint.ground", "navigation"):
        old[prefix + ".weight"] = torch.zeros_like(navigation.weight)
    counts = KeypointPolicy.initialize_front(model, old)
    assert sum(counts.values()) == sum(
        p.numel() for layer in modules.values() for p in layer.parameters()
    )
    assert all((p == 1).all() for layer in modules.values() for p in layer.parameters())
    for key, v in navigation.state_dict().items():
        assert torch.equal(v, fresh[key])
    del old["reader.bias"]
    with pytest.raises(RuntimeError, match="bias"):
        KeypointPolicy.initialize_front(model, old)


def test_navigation_uses_only_map_points_and_causal_state(kp):
    from keypoint_policy import Encoded, RollingNavigation

    torch.manual_seed(173)
    model = {"hidden_dim": 16, "action_dim": 8, "attention_heads": 2, "dropout": 0.0}
    nav = RollingNavigation(model, budget=5)
    # No local candidate table, region routing or old route-center features.
    m = SimpleNamespace(
        local=torch.randn(7, 16, requires_grad=True),
        rows=torch.tensor([0, 2, 5, 6]),
        xyz=torch.tensor([[float(i), 0.0, 0.0] for i in range(7)]),
    )
    x = {
        "position": torch.zeros(1, 3),
        "episode": torch.tensor([0]), "words": torch.ones(1, 3, 16),
        "rotation": torch.eye(3)[None],
        "edges": torch.tensor([1]),
        "visits": torch.tensor([[1, 0, 0, 0]]),
        "accessible": torch.tensor([[True, True, False, True]]),
        "geodesic": torch.tensor([[0.0, 3.0, float("inf"), 8.0]]),
        "departure": torch.tensor([[0, 1, 0, 1]]),
        "predecessor": torch.tensor([[0, 0, 0, 1]]),
    }
    z = torch.randn(1, 16, requires_grad=True)
    encoded = Encoded(m, nav.key(m.local[m.rows]))
    task = (None, torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool))
    y = nav(encoded, x, task, z, torch.tensor([0]), None)
    assert y.points.shape == (1, 4) and y.queries.shape == (1, 5, 8)
    assert y.points[0].isfinite().tolist() == [False, True, False, True]
    assert torch.equal(y.goal.isfinite(), x["accessible"])
    future = y.scores(torch.zeros(4, dtype=torch.long), torch.arange(1, 5))
    assert future[:, 0].isfinite().all() and future[:, 2].isneginf().all()
    assert y.length[0, 4].isneginf()
    (-y.points[0].log_softmax(0)[3] + y.stop.square().sum()).backward()
    assert nav.geometry[0].weight.grad[:, 9:].abs().sum() > 0
    assert z.grad.abs().sum() > 0 and m.local.grad[6].abs().sum() > 0
    assert m.local.grad[5].abs().sum() == 0
    for parts in nav.groups().values():
        assert all(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in layer.parameters()
            )
            for layer in parts if layer is not nav.update_plan  # single initial decision
        )


@pytest.mark.parametrize("revisit", [False, True])
def test_joint_suffix_probability_and_gradients_match_enumeration(kp, revisit):
    from keypoint_supervision import joint_plan_loss, targets

    if revisit:
        route = (0, 1, 0, 2)
        demo = SimpleNamespace(scene="a", route=route, cost=[3, 2, 1, 0], end=[1, 2, 3], terminal_start=3)
        progress, accepted = 0, [(1, 0, 2)]
        options = [(1, True)]
        n = 3
    else:
        route = tuple(range(13))
        cost = [4] * 4 + [3, 2, 2, 1, 1, 1, 1, 1, 0]
        demo = SimpleNamespace(scene="a", route=route, cost=cost, end=[1, 2, 3, 4, 6, 8, 9, 12, 12, 12, 12, 12], terminal_start=12)
        progress = 4
        accepted = [(5, 7, 12), (5, 8, 12), (6, 7, 12), (6, 8, 12), (6, 9, 12)]
        options = [(5, True), (6, True)]
        n = 13
    index = kp.PointIndex(graph(n, [(i, (i + 1) % n, 1.0) for i in range(n)]))
    m = SimpleNamespace(index=index, xyz=torch.zeros(n, 3))
    s = SimpleNamespace(scene="a", eid="x", samples=[{"t": progress, "node": route[progress], "options": options}])
    t = targets([s], m, {"x": demo})
    torch.manual_seed(173)
    scores = torch.randn(3, n, dtype=torch.double, requires_grad=True)
    log_probs = scores.log_softmax(1)
    actual = joint_plan_loss(log_probs, t).sum()
    paths = torch.stack([sum(log_probs[h, node] for h, node in enumerate(path)) for path in accepted])
    expected = -paths.logsumexp(0) / 3
    assert actual.item() == pytest.approx(expected.item(), abs=1e-12)
    actual_grad = torch.autograd.grad(actual, scores, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, scores)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
    assert actual >= 0 and actual_grad.isfinite().all()
    if not revisit:
        union = sum(log_probs[h, list(sorted({p[h] for p in accepted}))].logsumexp(0) for h in range(3))
        assert union > paths.logsumexp(0)
        assert (5, 9, 12) not in accepted


def test_selected_readout_matches_full_logits_and_gradients(kp):
    from keypoint_policy import point_logits, selected_point_logits

    torch.manual_seed(173)
    queries = torch.randn(5, 117, 8, requires_grad=True)
    keys = torch.randn(5, 19, 8, requires_grad=True)
    rows = torch.arange(19) * 2
    current = rows[:5]
    valid = torch.rand(5, 19) > 0.2
    origin = torch.tensor([4, 1, 0, 3, 0, 4, 1])
    horizon = torch.tensor([0, 2, 116, 51, 0, 1, 0])
    full = point_logits(queries, keys, valid, rows, current)[origin, horizon]
    selected = selected_point_logits(queries, keys, valid, rows, current, origin, horizon)
    torch.testing.assert_close(selected, full)
    a = torch.autograd.grad(selected.masked_fill(~selected.isfinite(), 0).square().sum(), (queries, keys), retain_graph=True)
    b = torch.autograd.grad(full.masked_fill(~full.isfinite(), 0).square().sum(), (queries, keys))
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y)
    empty = torch.empty(0, dtype=torch.long)
    assert selected_point_logits(queries, keys, valid, rows, current, empty, empty).shape == (0, 19)


@pytest.mark.parametrize("problem", [None, "architecture", "source", "mixed", "split", "tag", "weights"])
def test_warm_start_strictly_checks_weights_and_training_splits(kp, monkeypatch, tmp_path, problem):
    import json
    import train_k4

    source = tmp_path / "source"
    (source / "r2r-11").mkdir(parents=True)
    (source / "data").mkdir()
    checkpoint = source / "r2r-11/weights.pt"
    checkpoint.write_bytes(b"test")
    c = {k: {} for k in ("model", "history", "candidates", "policy", "map_architecture")}
    original = {**c, "training": {"sources": ["r2r"]}}
    info = {"train": ["a"], "unseen": ["v"], "diagnostic": {"r2r": [("a", "x")]}}
    manifest = dict(info)
    net, maps = torch.nn.Linear(2, 3), torch.nn.Linear(3, 2)
    state = {"tag": "r2r-11", "policy": net.state_dict(), "map": maps.state_dict()}
    if problem == "architecture":
        original["model"] = {"hidden": 99}
    elif problem == "source":
        original["training"]["sources"] = ["rxr"]
    elif problem == "mixed":
        original["training"]["sources"] = ["r2r", "rxr"]
        info["diagnostic"]["rxr"] = [("a", "rxr/2")]
    elif problem == "split":
        manifest["train"] = ["v"]
    elif problem == "tag":
        state["tag"] = "r2r-12"
    elif problem == "weights":
        state["policy"] = {}
    (source / "data/config.json").write_text(json.dumps(original))
    (source / "english.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(train_k4, "load", lambda _: state)
    if problem is not None:
        with pytest.raises((ValueError, RuntimeError)):
            train_k4.warm_start(checkpoint, c, info, net, maps)
    else:
        result = train_k4.warm_start(checkpoint, c, info, net, maps)
        assert result["strict"] and not result["optimizer_restored"]


def test_point_grounding_is_identity_then_trains_all_parts(kp):
    from keypoint_policy import PointGrounding

    torch.manual_seed(173)
    module = PointGrounding(16, 8, 2, 0.0)
    keys = torch.randn(2, 37, 8)
    words = torch.randn(2, 5, 16)
    mask = torch.tensor([[True, True, True, False, False], [True] * 5])
    assert torch.equal(module(keys, words, mask), keys)
    opt = torch.optim.SGD(module.parameters(), lr=0.1)
    target = torch.randn_like(keys)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        (module(keys, words, mask) - target).square().mean().backward()
        opt.step()
    for layer in (module.norm, module.words, module.fuse):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.parameters())
    padded = words.clone()
    padded[0, 3:] = 1000
    assert torch.equal(module(keys, words, mask), module(keys, padded, mask))
    changed = words.clone()
    changed[0, :3] *= -1
    original, altered = module(keys, words, mask), module(keys, changed, mask)
    assert not torch.equal(original[0, -1], altered[0, -1])
    assert torch.equal(original[1], altered[1])


def test_joint_schedule_preserves_full_r2r_and_rxr_order(kp):
    from rxr_scratch_batches import Pool, joint_schedule, schedule

    def make(prefix, n):
        routes = {("a", i): [f"{prefix}{i}/{j}" for j in range(3)] for i in range(n)}
        demos = {eid: SimpleNamespace(scene="a") for ids in routes.values() for eid in ids}
        return Pool(demos, {}, routes, {})

    pools = {"r2r": make("", 14), "rxr": make("rxr/", 25)}
    plan = joint_schedule(pools, "173")
    assert [b for src, b in plan if src == "r2r"] == schedule(pools["r2r"], "173")
    assert [b for src, b in plan if src == "rxr"] == schedule(pools["rxr"], "173/rxr")
    assert {src for src, _ in plan[:2]} == {src for src, _ in plan[-2:]} == set(pools)
    assert plan == joint_schedule(pools, "173")
    with pytest.raises(ValueError):
        joint_schedule({"r2r": pools["r2r"]}, "173")


def test_joint_epoch_counts_and_audits_both_sources(kp, monkeypatch, tmp_path):
    import train_k4
    from rxr_scratch_batches import Pool, joint_schedule

    pools = {}
    for src in ("r2r", "rxr"):
        routes = {("a", i): [f"{src}-{i}/{j}" for j in range(3)] for i in range(8)}
        texts = {i: None for group in routes.values() for i in group}
        demos = {i: SimpleNamespace(scene="a", cost=[2]) for i in texts if i[-1] != "2"}
        pools[src] = Pool(demos, texts, routes, {})
    plan = joint_schedule(pools, "test")
    log = []

    def update(net, maps, pool, batch, opt, check, *, trials, stops, online):
        assert not trials and not online and stops is None
        n = float(len(batch[0]))
        return dict(decisions=3*n, go_labels=2*n, branch_hits=n, point_hits=n, same_pairs=0, different_pairs=0,
                    replan_states=0, efficient_hits=n,
                    length_hits=n, forecast_labels=3*n, ignored_early_stops=0.)

    monkeypatch.setattr(train_k4, "update", update)
    monkeypatch.setattr(train_k4, "record", lambda _, fn, row: log.append((fn, row)))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    model = SimpleNamespace(train=lambda: None)
    lr = SimpleNamespace(step=lambda: None, get_last_lr=lambda: [0.01])
    fit = train_k4.train(tmp_path, model, model, pools, plan, None, lr, "r2r-01")
    assert (fit["demos"], fit["instructions"], fit["states"]) == (32, 48, 96)
    assert {r["source"] for fn, r in log if fn == "audits.jsonl"} == set(pools)
    for row in fit["by_source"].values():
        assert (row["steps"], row["decisions"], row["go"]) == (2, 48, 32)
    with pytest.raises(ValueError, match="Repeated"):
        train_k4.train(tmp_path, model, model, pools, plan + plan, None, lr, "r2r-01")


def test_only_executable_routes_are_used_for_training_probes(kp):
    from rxr_scratch_batches import Pool, training_probes

    def demo():
        return SimpleNamespace(scene="a", route=[2, 7], words=torch.ones(3, 768),
                               samples=[{"initial_rotation": [0, 0, 0, 1]}])

    p = Pool({"rxr/1": demo(), "rxr/2": demo()}, {}, {}, {}, {"rxr/3": 119})
    info = {"train": ["a"], "unseen": ["b"], "diagnostic": {"rxr": [["a", "rxr/1"]]}}
    roster = {"online": [("rxr", "a", f"rxr/{i}") for i in (1, 2, 3)]}
    result = training_probes(info, roster, {"rxr": p}, 2)
    assert result["diagnostic"]["rxr"] == [("a", "rxr/1"), ("a", "rxr/2")]
    assert [start.eid for start in p.starts["a"]] == ["rxr/1", "rxr/2"]
    assert all(start.node == 2 for start in p.starts["a"])
    with pytest.raises(ValueError):
        training_probes(info, roster, {"rxr": p}, 3)


def test_over_budget_after_expansion_rejected_without_truncating(kp):
    from keypoint_supervision import OverBudget, prepare

    g = graph(119, [(i, i + 1, 1) for i in range(118)] + [(0, 2, 4)])
    prefix = SimpleNamespace(samples=[dict(node=0, start=0, label={"route": [118]})],
                             events=[(None, 0)])
    with pytest.raises(OverBudget) as error:
        prepare(prefix, g, {}, [0, *range(2, 119)])
    assert error.value.edges == 118


def test_memory_chunks_keep_full_demonstrations(kp):
    from rxr_scratch_batches import chunks

    batch = [SimpleNamespace(samples=range(i)) for i in (6, 11, 5, 17)]
    parts = list(chunks(batch, points=6000))
    assert parts == [batch[:2], batch[2:3], batch[3:]]


def test_directed_geodesic_matches_executor_including_zero_edges(kp):
    g = graph(5, [(0, 1, 0.0), (1, 2, 2.5), (2, 0, 1.0), (2, 3, 4.0)])
    index = kp.PointIndex(g)
    distances = index.geodesic(range(5))
    for u in range(5):
        for v in range(5):
            if u == v:
                assert distances[u, v] == 0
            elif index.accessible([u])[0, v]:
                assert distances[u, v] == pytest.approx(kp.shortest_path(g, u, v)[1])
            else:
                assert np.isinf(distances[u, v])


def test_route_columns_follow_executor_on_ties_with_sparse_ids(kp):
    # The higher ID is inserted first, but the executor settles 3 before 5.
    g = graph(10, [(1, 5, 1), (1, 3, 1), (5, 7, 1), (3, 7, 1),
                   (7, 8, 0), (8, 7, 0), (8, 9, 2)])
    g.links = {k: v for k, v in g.links.items() if k in {1, 3, 5, 7, 8, 9}}
    index = kp.PointIndex(g)
    rows = index.rows.tolist()
    distances, first, last = index.routes(rows)
    assert rows[first[0, -1]] == 3 and rows[last[0, -1]] == 8
    for i, u in enumerate(rows):
        for j, v in enumerate(rows):
            if u == v or not np.isfinite(distances[i, j]):
                assert first[i, j] == last[i, j] == i
                continue
            path, meters = kp.shortest_path(g, u, v)
            assert distances[i, j] == pytest.approx(meters)
            assert rows[first[i, j]] == path[0]
            assert rows[last[i, j]] == ([u] + path)[-2]


def test_executable_geometry_rotates_with_robot_and_masks_unreachable(kp):
    from keypoint_policy import spatial

    xyz = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]])
    x = dict(position=xyz[:1], rotation=torch.tensor([[[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]]),
             departure=torch.tensor([[0, 1, 1, 0]]), predecessor=torch.tensor([[0, 0, 1, 0]]),
             geodesic=torch.tensor([[0., 1., 2., torch.inf]]),
             accessible=torch.tensor([[True, True, True, False]]), visits=torch.zeros(1, 4))
    features = spatial(xyz[None] @ x["rotation"], x, xyz)
    assert features.shape == (1, 4, 17) and features.isfinite().all()
    assert features[0, 2, 9:15].tolist() == [0., 0., 1., -1., 0., 0.]
    assert features[0, 2, 15:].tolist() == pytest.approx([np.log(3), np.log(3 - np.sqrt(2))])
    assert features[0, [0, 3], 9:].count_nonzero() == 0


def test_branch_loss_sums_probability_of_executable_first_edge(kp):
    from keypoint_supervision import branch_loss

    logits = torch.tensor([[-torch.inf, 0., 0., 0., 0., -torch.inf]], requires_grad=True)
    departure = torch.tensor([[0, 1, 2, 1, 1, 0]])
    legal = torch.tensor([[1, 3, -1]])
    value = branch_loss(logits.log_softmax(1), departure, legal)
    assert value.item() == pytest.approx(-np.log(0.75))
    value.sum().backward()
    # Point 4 leaves the demonstration later but starts with the right edge.
    assert logits.grad[0, 4] < 0 < logits.grad[0, 2]
    assert logits.grad[0, [0, 5]].count_nonzero() == 0


def test_full_destination_differs_from_early_stop_and_mask_has_no_stop_gradient(kp):
    from cognitive_vln.map_policy.candidates import RouteState
    from cognitive_vln.map_policy.dataset import Segment
    from keypoint_supervision import decisions, inputs, loss, pose, prepare, targets

    # Visiting node 1 twice distinguishes causal progress from node membership.
    g = graph(5, [(0,1,1), (1,2,1), (2,1,1), (1,3,1), (3,4,1), (1,4,1)])
    q = [0.,0.,0.,1.]
    state = RouteState(g, 0, q)
    raw = (0, 1, 2, 1, 3, 4)
    events, samples = [], []
    for i, node in enumerate(raw[:4]):
        if i:
            state.advance(node)
        events.append(state.event)
        samples.append(dict(pose(i, 0, q, node, state.position.tolist(), state.rotation),
                            label={"route":[1,2,3,4]}))
    prefix = Segment("a","x",torch.ones(1,768),events,samples)
    demo = prepare(prefix, g, {}, raw)
    assert demo.route==raw and demo.terminal_start==3 and demo.route[-1]==4
    assert len(demo.events)==6 and len(prefix.events)==4
    seg = decisions(demo,g)
    m = SimpleNamespace(index=kp.PointIndex(g), xyz=torch.tensor(g.xyz),
                        rows=torch.arange(5), ids=g.ids)
    x = inputs([seg],m)
    assert not {"stop_mask","goal","terminal_start","length"} & set(x)
    t = targets([seg],m,{"x":demo})
    assert t["goal"].tolist()==[4]*len(seg.samples)
    assert t["stop_mask"].tolist()==[r["t"]<3 or r["t"]==5 for r in seg.samples]
    assert not t["stop_mask"].all()
    n=len(seg.samples)
    y=SimpleNamespace(stop=torch.zeros(n,requires_grad=True),goal=torch.zeros(n,5),
                      length=torch.zeros(n,117),scores=lambda origin,horizon,*,width: torch.zeros(len(origin),5))
    action, *_=loss(y,x,t)
    action.sum().backward()
    assert y.stop.grad[0]>0 and y.stop.grad[-1]<0
    assert (y.stop.grad[~t["stop_mask"]]==0).all()
    with pytest.raises(ValueError,match="Mismatched"):
        prepare(prefix,g,{},raw[:-1])


def test_noncanonical_edge_preserves_terminal_index(kp):
    from cognitive_vln.map_policy.dataset import Segment
    from keypoint_supervision import prepare
    g = graph(4, [(0,2,3), (0,1,1), (1,2,1), (2,3,1)])
    prefix=Segment("a","x",torch.ones(1,768),[(None,0),(None,2)],
                   [dict(node=u,start=0,initial_rotation=[0.,0.,0.,1.],
                         label={"route":[1,2,3]}) for u in (0,2)])
    demo=prepare(prefix,g,{},[0,2,3])
    assert demo.route==(0,1,2,3) and demo.terminal_start==2


def test_verified_routes_rebuild_history_and_reject_wrong_source_or_goal(kp):
    from cognitive_vln.map_policy.dataset import Segment
    from keypoint_supervision import prepare

    g = graph(4, [(0,1,1), (1,2,1), (2,3,1), (1,3,1)])
    seg = Segment("a", "x", torch.ones(1,768), [(None,0), (None,1), (None,2)],
                  [dict(node=u, start=0, initial_rotation=[0.,0.,0.,1.],
                        label={"route":[1,2,3]}) for u in (0,1,2)])
    raw = [0,1,2,3]
    proof = dict(raw=raw, nodes=[0,1,3], terminal=1, repaired=True)
    d = prepare(seg, g, {}, raw, reference=proof)
    assert d.route == (0,1,3) and d.terminal_start == 1
    assert [u for _,u in d.events] == [0,1,3]
    assert [s["node"] for s in d.samples] == [0,1,3]
    assert [u for _,u in seg.events] == [0,1,2]
    for invalid in (dict(raw=[0,1,3]), dict(nodes=[0,1,2]), dict(repaired=False),
                    dict(terminal=3), dict(over_budget=3)):
        with pytest.raises(ValueError):
            prepare(seg, g, {}, raw, reference={**proof, **invalid})


def test_full_reference_audit_rechecks_join_and_anchor_after_repair(kp):
    from prepare_keypoint_references import certify

    g = graph(5, [(0,1,1), (1,4,3), (4,2,2), (1,2,1)])
    surface = SimpleNamespace(distance=lambda a,b: float(np.linalg.norm(a-b)))
    episode = dict(id="x", start=g.xyz[0], goal=g.xyz[2],
                   locations=g.xyz[:3], anchors=g.xyz[:3])
    aligner = SimpleNamespace(
        attach=lambda p: 0, labels={"corridor_m": .15, "anchor_attachment_m": .2},
        demonstration=lambda *args: ([0,1,2], [], [], "OFF_ROUTE"))
    raw = (0,1,4,2)
    assert certify(g, surface, aligner, episode, raw, 10, .75) == dict(
        raw=raw, nodes=(0,1,2), repaired=True, terminal=2)
    assert certify(g, surface, aligner, episode, raw, 2, .75)["over_budget"] == 3
    with pytest.raises(ValueError, match="anchor"):
        certify(g, surface, aligner, dict(episode, anchors=g.xyz[[0,4,2]]), raw, 10, .75)
    aligner.demonstration = lambda *args: (raw, [], [], "OFF_ROUTE")
    with pytest.raises(ValueError, match="original goal"):
        certify(g, surface, aligner, episode, raw, 10, .75)


def test_anchor_candidate_requires_all_visits_and_rebuilds_decisions(kp):
    from cognitive_vln.map_policy.dataset import Segment
    from keypoint_supervision import prepare
    from prepare_keypoint_references import anchor_candidate

    g = graph(5, [(0,1,1), (1,2,1), (2,3,1), (1,3,1.9), (3,4,1)])
    raw = (0,1,2,3,4)
    visits = [0,1,3,4]
    episode = dict(goal=g.xyz[4], locations=g.xyz, anchors=g.xyz[visits])
    surface = SimpleNamespace(distance=lambda a,b: float(np.linalg.norm(a-b)))
    labels = dict(corridor_m=1., anchor_attachment_m=.85)
    ref = dict(raw=raw, nodes=raw, terminal=4, repaired=False)
    option = anchor_candidate(g, surface, labels, episode, ref, visits, 117, .75)
    assert option == dict(nodes=(0,1,3,4), original_visits=visits, visits=[0,1,2,3],
                          saved=1, terminal=3)
    assert anchor_candidate(g, surface, labels, dict(episode, anchors=g.xyz),
                            ref, list(raw), 117, .75) is None
    seg = Segment("a", "x", torch.ones(1,768), [(None,u) for u in raw],
                  [dict(node=u, start=0, initial_rotation=[0.,0.,0.,1.],
                        label={"route":raw[1:]}) for u in raw])
    ref["alternative"] = option
    assert prepare(seg,g,{},raw,reference=ref).cost[0] == 2
    d = prepare(seg,g,{},raw,reference=ref,alternative=option)
    assert d.route == (0,1,3,4) and d.cost[0] == 1 and d.terminal_start == 3
    assert [u for _,u in d.events] == [0,1,3,4]
    for invalid in (dict(original_visits=[0,1,2,4]), dict(nodes=[0,2,3,4]), dict(saved=2)):
        bad = dict(option, **invalid)
        with pytest.raises(ValueError, match="Anchor route"):
            prepare(seg,g,{},raw,reference=dict(ref, alternative=bad),alternative=bad)


def test_anchor_indices_include_extra_arrivals_after_float_tie(kp):
    from prepare_keypoint_references import anchor_candidate

    g = graph(8, [(0,1,1), (1,2,4), (2,3,1), (3,5,1),
                  (2,5,.8372163820472289), (2,4,.4), (4,5,.4372163820472288),
                  (5,6,1), (6,7,1), (5,7,1.9)])
    assert kp.shortest_path(g,1,5)[0] == [2,5]
    assert kp.shortest_path(g,2,5)[0] == [4,5]
    route = (0,1,2,3,5,6,7)
    ref = dict(raw=route, nodes=route, terminal=6, repaired=False)
    surface = SimpleNamespace(distance=lambda a,b: float(np.linalg.norm(a-b)))
    labels = dict(corridor_m=1., anchor_attachment_m=.85)
    episode = dict(goal=g.xyz[7], locations=g.xyz, anchors=g.xyz[[0,1,5,7]])
    option = anchor_candidate(g, surface, labels, episode, ref, [0,1,4,6], 117, .75)
    assert option["nodes"] == (0,1,2,4,5,7)
    assert option["visits"] == [0,1,4,5] and option["saved"] == 1


def test_anchor_routes_respect_room_sequence_and_every_paraphrase(kp):
    from keypoint_alignment import select_anchor_routes

    g = graph(5, [])
    alternative = dict(nodes=[0,1,3,4])
    proof = {i: dict(nodes=[0,1,2,3,4], alternative=alternative) for i in ("x","y")}
    group = [("r2r",dict(id=i, trajectory="a", rotation=[0,0,0,1],text=text))
             for i,text in (("x","turn right"),("y","walk forward"))]
    rooms = [(1,), (1,), (1,), (2,), (2,)]
    assert select_anchor_routes(g, rooms, proof, group) == {"x":alternative, "y":alternative}
    assert not select_anchor_routes(g, [(1,), (1,), (3,), (2,), (2,)], proof, group)
    group[1][1]["text"] = "turn left"
    assert not select_anchor_routes(g, rooms, proof, group)


def test_validation_goals_are_90_percent_rounded_up(kp):
    from train_k4 import R2R_TARGET, RXR_TARGET
    assert (R2R_TARGET,RXR_TARGET)==(1656,3303)
