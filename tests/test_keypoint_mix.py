"""Joint training isolation, route interpretation and exposure guarantees."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest


def test_control_matches_exact_reference_batches(tmp_path):
    import json
    from train_keypoint_mix import compare_schedule

    folder = tmp_path / "joint-01"
    folder.mkdir()
    (folder / "schedule.json").write_text(json.dumps([["rxr", ["a", "b"]], ["r2r", ["c"]]]))
    plan = [("rxr", (["a", "b"], [])), ("r2r", (["c"], []))]
    assert compare_schedule(tmp_path, "joint-01", plan)
    for bad in (plan[::-1], plan[:1], [("rxr", (["b", "a"], [])), plan[1]]):
        with pytest.raises(ValueError, match="batch order"):
            compare_schedule(tmp_path, "joint-01", bad)
    assert not compare_schedule(tmp_path, "joint-02", plan)


def test_boundary_allows_only_the_new_stop_policy_in_control(tmp_path, monkeypatch):
    import train_keypoint_mix as mix

    original = dict.fromkeys(("model", "history", "policy", "candidates", "data", "labels", "navigation"))
    original.update(map_architecture={}, training=dict(initialization="encoder", seed=7, min_epochs=8,
                                                       patience=5, max_epochs=12))
    (tmp_path / "data").mkdir()
    mix.write(tmp_path / "data/config.json", original)
    mix.write(tmp_path / "initialization.json", dict(warm_start=dict(checkpoint=1, optimizer_restored=False)))
    monkeypatch.setattr(mix.k, "file_info", lambda path: 1)
    trial = dict(original, training=dict(original["training"], raw_map_control="ref", initialization="raw",
                                         **mix.k.R2R_STOPPING))
    with pytest.raises(ValueError, match="schedule"):
        mix.verify_control(tmp_path, trial, None)
    mix.verify_control(tmp_path, trial, None, at_boundary=True)
    for field in ("seed", "max_epochs", "min_gain_pp"):
        changed = dict(trial, training=dict(trial["training"], **{field: 99}))
        with pytest.raises(ValueError, match="schedule"):
            mix.verify_control(tmp_path, changed, None, at_boundary=True)


def test_raw_map_excludes_both_learned_policy_modules():
    from train_keypoint_mix import shared_policy

    source = {"maps.adapter": 0, "semantic.input": 1, "history.gru": 2,
              "reader.language": 3, "navigation.key": 4}
    assert shared_policy(source) == {"history.gru": 2, "reader.language": 3, "navigation.key": 4}
    with pytest.raises(ValueError, match="learned-map"):
        shared_policy({"maps.adapter": 0, "reader.language": 3})


def test_raw_directory_excludes_cached_learned_vectors(tmp_path, monkeypatch):
    import keypoint_model as km
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(km, "static_source", lambda _: {"run_id": "source"})
    data = dict.fromkeys(("node_ids", "node_kind", "coordinates", "coordinate_valid",
                          "edge_references", "decision_flags", "decision_edges", "decision_features",
                          "object_approach_index", "region_rows", "region_member_ptr",
                          "region_member_rows", "region_passage_index", "node_region_ptr",
                          "base_region_mask"), [])
    data.update(metadata=dict(scene="s", run_id="source"), records=dict(source={"scene": "s"}))
    excluded = {"node_embeddings", "region_content", "region_topology"}
    data.update({k: torch.full((3, 4), torch.nan) for k in excluded})
    torch.save(data, tmp_path / "s.pt")
    c = {"data": {"memory_root": str(tmp_path), "map_text": "frozen"}}
    raw = km.GraphInputs(c, "s", raw=True)
    assert raw.d.keys().isdisjoint(excluded)
    monkeypatch.setattr(km, "static_source", lambda _: {"run_id": "other"})
    with pytest.raises(ValueError, match="Stale graph"):
        km.GraphInputs(c, "s", raw=True)


def test_raw_projection_keeps_direct_room_links_and_blocks_unseen_training():
    from dataclasses import replace
    from keypoint_model import KeypointMap, KeypointMaps, raw_features
    torch = pytest.importorskip("torch")
    m = KeypointMap(scene="s", ids=list(range(5)), local=None, topology=None,
                    xyz=torch.arange(15).reshape(5, 3).float(), kind=None,
                    valid=torch.ones(5, dtype=torch.bool), regions=torch.tensor([2, 3, 4]),
                    descriptions=torch.eye(5), flags=torch.zeros(5, 2),
                    links=None, link_features=None, link_counts=None, members=None,
                    index=None, rows=torch.tensor([0, 1]), approach=None)
    index = dict(region_rows=m.regions, base_region_mask=torch.ones(3, dtype=torch.bool),
                 node_region_ptr=torch.zeros(6, dtype=torch.long),
                 region_passage_index=torch.tensor([[0], [3], [0]]))
    raw = raw_features(m, index)
    torch.testing.assert_close(raw.topology[:2], raw.local[[3, 2]])
    assert not raw.topology[2].count_nonzero()
    with pytest.raises(ValueError, match="encoded features"):
        raw_features(replace(m, local=torch.ones(5, 1)), index)
    # Only the shared, pointwise linear projection may learn map-side weights.
    maps = KeypointMaps.__new__(KeypointMaps)
    torch.nn.Module.__init__(maps)
    maps.raw = True
    maps.projection = torch.nn.Linear(11, 8, bias=False)
    maps.allowed, maps.unseen, maps.memories = {"s"}, set(), {"s": raw}
    y = maps(raw)
    assert y.local.shape == (5, 8) and y.topology.shape == (3, 8)
    (y.local.sum() + y.topology.sum()).backward()
    assert maps.projection.weight.grad.norm() > 0
    assert set(maps.audit_groups()) == {"projection"}
    maps.allowed, maps.unseen = set(), {"s"}
    with pytest.raises(ValueError, match="validation inputs"):
        maps(raw)
    maps.eval()
    with pytest.raises(ValueError, match="training buildings"):
        maps(raw)
    with torch.no_grad():
        assert maps(raw).local.shape == (5, 8)


def test_rewordings_keep_order_and_directions():
    from keypoint_augment import rewrite, TRAIN, PROBE
    src = "Walk past the first chair. Turn right before the stairs. Stop near the desk."
    assert rewrite(src, TRAIN) == "Go past the first chair. Make a right turn before the stairs. Stop close to the desk."
    assert rewrite(src, PROBE) != rewrite(src, TRAIN)
    with pytest.raises(ValueError):
        rewrite(src, {"turn right": "turn left"})


def test_replay_geometry_with_right_and_left_turn():
    from keypoint_augment import geometry

    xyz = np.array([(0., 0., 0.), (0., 0., -2.), (2., 0., -2.), (2., 0., -5.)])
    g = SimpleNamespace(xyz=xyz, edge=lambda a, b: SimpleNamespace(path=xyz[[a,b]]))
    assert geometry(g, [0,1,2,3], 0) == [[0, 2.], [90, 2.], [-90, 3.]]
    assert geometry(g, [0,1,2,3], 90)[0] == [-90, 2.]
    xyz[3,1] = 2
    assert geometry(g, [0,1,2,3], 0) is None


def test_select_originals_by_actual_input_and_exclude_conflicting_supervision():
    from keypoint_augment import select_commands

    def row(i, start, end, h=0., text="Go to the chair.", source="scale"):
        return dict(id=i, source=source, nodes=[start, 1, end], heading=h, text=text)

    rows = [row(i, i, 9) for i in range(6)] + [
        row(6, 0, 9, 360.), row(7, 0, 8, 90.), row(8, 1, 8),
        row(9, 2, 7, text="Reserved."), row(10, 2, 7, source="landmarks"),
    ]
    rejected = Counter()
    selected = select_commands(rows, {"reserved"}, Counter({"go to the chair": 3}), rejected)
    assert [r["id"] for r in selected] == [0, 2, 3, 4, 5, 7]
    assert rejected == dict(duplicate_input=1, conflicting_routes=2, reserved_text=1, template_limit=1)


def test_scale_demo_stop_only_at_final_suffix():
    from keypoint_mixed_data import scale_demo
    from cognitive_vln.map_policy.geometry_graph import Edge, GeometryGraph

    xyz = np.array([(0., 0., -i) for i in range(6)])
    g = GeometryGraph(xyz, list("abcdef"), range(6), {"radius_m": 3, "min_move_m": .3})
    for i in range(5):
        g.add(i, i+1, Edge(xyz[[i, i+1]], 1.))
    r = dict(id="demo", nodes=list(range(6)), stops=[1,4,5], heading=90)
    demo = scale_demo("s", r, None, g, {})
    assert demo.terminal_start == 4 and demo.route[-1] == 5
    assert demo.samples[0]["initial_rotation"][1] == pytest.approx(-.5 ** .5)
    with pytest.raises(ValueError):
        scale_demo("s", dict(r, stops=[0,5]), None, g, {})


def test_full_english_inputs_never_trade_for_extra_data():
    from keypoint_mixed_data import epoch_pools, make_plan
    from rxr_scratch_batches import Pool

    def demo(i, s):
        return SimpleNamespace(scene=s, eid=i, route=(0, 1), words=i,
                               samples=[dict(initial_rotation=[0., 0., 0., 1.])])
    pools, variants, tasks = {}, {}, {}
    for src in ("r2r", "rxr"):
        ds = {f"{src}/{i}": demo(f"{src}/{i}", "core") for i in range(24)}
        ids = list(ds)
        pools[src] = Pool(ds, {i:i for i in ids}, {i:ids[i:i+2] for i in range(0,24,2)}, {},
                          raw_starts={i: (0., 0., 0.) for i in ids})
        variants.update({i:demo("rewrite/"+i, "core") for i in ids})
    for src in ("scale", "geometry"):
        for i in range(21):
            key = f"{src}/{i}"
            tasks[key] = demo(key, src)
    seen = Counter()
    for epoch in range(1,9):
        current = epoch_pools(pools, variants, tasks, epoch)
        seq = make_plan(current, epoch)
        for src, (ids, groups) in seq:
            seen.update(ids)
        for name, p in current.items():
            rows = [i for src,(ids,_) in seq if src == name for i in ids]
            assert len(rows) == len(set(rows)) and set(rows) == p.demos.keys()
            if name in pools:
                texts = [i for src,(_,groups) in seq if src == name for g in groups for i in g]
                assert sorted(texts) == sorted(p.texts)
                assert set(pools[name].demos) <= set(rows)
    assert all(seen[i] == 1 for i in tasks)
    assert all(seen[i] == 8 and seen[d.eid] == 2 for i,d in variants.items())


def test_wording_probe_is_paired():
    from train_keypoint_mix import paired_metrics

    old = {k: {"success":k < 3} for k in range(6)}
    new = {k: {"success":k > 2} for k in (0,2,5)}
    assert paired_metrics(old,new) == dict(n=3, original=2, reworded=1, lost=2, gained=1, delta=-1/3)
    with pytest.raises(ValueError):
        paired_metrics(new,old)


def test_steering_order_cannot_be_explained_by_a_landmark_side():
    from keypoint_alignment import align_events

    g = SimpleNamespace(xyz=np.array([[0.,0.,0.], [0.,0.,-1.], [1.,0.,-1.], [1.,0.,-2.]]))
    row = dict(nodes=[0,1,2,3], heading=0, text="Door on the left. Turn right. Turn left.")
    assert align_events(row, g, []) == []
    assert align_events(dict(row, text="Turn left and turn right."), g, []) is None
    assert align_events(dict(row, text="Turn around."), g, []) is None
    assert align_events(dict(row, text="Turn right then turn right."), g, []) is None


def test_turn_and_room_evidence_require_one_chronological_route():
    from keypoint_augment import grounded_steps, raw_ok

    graph = SimpleNamespace(xyz=np.array([[0.,0.,0.], [0.,0.,-1.], [1.,0.,-1.], [2.,0.,-1.]]))
    text = "Pass the couch. Turn right at the door. Stop by the sink."
    row = dict(nodes=[0,1,2,3], heading=0, text=text)
    names = [{"sofa": 1.}, {"door": 1.}, {}, {"sink": 1.}]
    assert grounded_steps(row, graph, names) == [
        [text.index("couch"), 0], [text.index("door"), 1], [text.index("sink"), 3]]
    reversed_rooms = [names[1], names[0], {}, names[3]]
    assert raw_ok(text, row["nodes"], reversed_rooms)
    assert grounded_steps(row, graph, reversed_rooms) is None
    # A turn before the first landmark cannot satisfy an instruction to turn later.
    late = [{}, {}, {"sofa": 1.}, {"door": 1., "sink": 1.}]
    assert grounded_steps(row, graph, late) is None


def unseen_rollout(success):
    return dict(split="val_unseen", episodes=1839, success=success / 1839,
                counts={"success": success}, spl=0.4, ndtw=0.5)


def test_staged_plateau_skips_next_fit_and_still_verifies(tmp_path, monkeypatch):
    import train_keypoint_mix as mix

    folder = tmp_path / "epoch-updates" / "joint-03"
    folder.mkdir(parents=True)
    rows = [dict(phase="joint", tag=f"joint-{i:02d}", r2r=unseen_rollout(n))
            for i, n in enumerate((991, 978, 990), 1)]
    config = dict(training=dict(learning_rates={}, feedback={}))
    monkeypatch.setattr(mix.keypoint_epoch, "setup_root", lambda root: folder)
    monkeypatch.setattr(mix, "setup", lambda *a, **kw: (config,) + (None,)*9)
    monkeypatch.setattr(mix, "supplement", lambda *a: ({}, set()))
    monkeypatch.setattr(mix.keypoint_epoch, "resume_epoch", lambda *a: (rows, None, None))
    monkeypatch.setattr(mix, "epoch_pools", lambda *a, **kw: pytest.fail("unexpected extra epoch"))
    calls = []
    monkeypatch.setattr(mix, "final_evaluation", lambda *args: calls.append(args[-1]))
    mix.run(tmp_path, None, 12)
    assert calls == [rows] and not (tmp_path / "joint-04").exists()
    assert mix.read(tmp_path / "joint.exit") == mix.read(tmp_path / "verify.exit") == 0


def test_joint_intermediate_only_validates_complete_unseen(tmp_path, monkeypatch):
    import train_k4 as k

    model = SimpleNamespace(eval=lambda: None)
    rows = []
    monkeypatch.setattr(k, "evaluate_auxiliary", lambda *a: pytest.fail("early diagnostics"))
    monkeypatch.setattr(k, "plan_statistics", lambda files: dict(episodes=1839))
    for epoch, score in enumerate([900, 800, 700], 1):
        tag = f"joint-{epoch:02d}"
        dest = tmp_path / tag
        dest.mkdir()
        k.write(dest / "fit.json", {"steps": 15})
        result = unseen_rollout(score)
        ev = SimpleNamespace(run=lambda *args: result)
        if epoch == 3:
            result["episodes"] -= 1
            with pytest.raises(ValueError, match="Incomplete"):
                k.evaluate_epoch(tmp_path, {}, model, model, ev, None, {}, rows, tag, phase="joint")
            assert k.read(tmp_path / f"r2r-{tag}.exit") != 0
        else:
            k.evaluate_epoch(tmp_path, {}, model, model, ev, None, {}, rows, tag, phase="joint")
    assert len(rows) == 2 and all("rxr" not in row and "train_probe" not in row for row in rows)
    assert k.read(tmp_path / "best.json")["tag"] == "joint-01"
    assert k.read(tmp_path / "r2r-status.json")["stale"] == 1


@pytest.mark.parametrize("changed", [False, True])
def test_joint_final_evaluates_one_winner(tmp_path, monkeypatch, changed):
    import train_keypoint_mix as mix

    k = mix.k
    calls = []
    rows = [dict(tag=f"joint-{i:02d}", phase="joint", r2r=unseen_rollout(n))
            for i, n in enumerate((900, 1000, 800), 1)]
    for row in rows:
        (tmp_path / row["tag"]).mkdir()
        (tmp_path / row["tag"] / "weights.pt").touch()

    def replay(net, maps, epoch, dest):
        calls.append(("replay", epoch))
        return rows[1]["r2r"]

    def extra(out, c, net, maps, seen, ev, pools, dest, tag, epoch):
        calls.append(("extra", epoch))
        assert dest == tmp_path / "best-eval" and tag == "best"
        return dict(rxr={"sr": 0.5}, val_seen={}, train_probe={})

    def wording(out, c, net, maps, held, dest):
        calls.append(("wording", held))
        k.write(dest / "paired.json", {"n": 512})

    monkeypatch.setattr(k, "restore", lambda out, tag, *a: calls.append(("restore", tag)))
    monkeypatch.setattr(k, "outcomes", lambda p: changed and p.parent.name == "best-eval")
    monkeypatch.setattr(k, "evaluate_auxiliary", extra)
    monkeypatch.setattr(mix, "wording_probe", wording)
    args = (tmp_path, {}, None, None, SimpleNamespace(run=replay), None, {}, "held", rows)
    if changed:
        with pytest.raises(ValueError, match="replay changed"):
            mix.final_evaluation(*args)
        assert calls == [("restore", "joint-02"), ("replay", 2)]
        assert not (tmp_path / "summary.json").exists()
        return
    mix.final_evaluation(*args)
    assert calls == [("restore", "joint-02"), ("replay", 2), ("extra", 2), ("wording", "held")]
    summary = k.read(tmp_path / "summary.json")
    assert summary["stop_reason"] == "epoch_budget" and not summary["scale_rotation_complete"]
    assert summary["best_r2r"]["tag"] == "joint-02" and summary["wording"]["n"] == 512
    assert "best_rxr" not in summary and "rxr" not in summary["final"]
    assert (tmp_path / "best_r2r.pt").resolve().parent.name == "joint-02"
    assert (tmp_path / "final.pt").resolve().parent.name == "joint-03"


def test_joint_optimizer_keeps_step_and_current_rate(monkeypatch):
    import torch
    from keypoint_joint_resume import restore_optimizer

    def fresh():
        p = torch.nn.Parameter(torch.ones(2))
        opt = torch.optim.AdamW([p], lr=0.01)
        return p, opt, torch.optim.lr_scheduler.StepLR(opt, step_size=1)

    p, opt, lr = fresh()
    p.sum().backward()
    opt.step()
    lr.step()
    checkpoint = dict(optimizer=opt.state_dict(), schedule=lr.state_dict(),
                      cpu_rng=torch.get_rng_state(), cuda_rng="cuda")
    restored = []
    monkeypatch.setattr(torch.cuda, "set_rng_state", restored.append)
    other, new_opt, new_lr = fresh()
    restore_optimizer(new_opt, new_lr, checkpoint, 1)
    assert restored == ["cuda"] and new_lr.get_last_lr() == lr.get_last_lr()
    assert torch.equal(new_opt.state[other]["exp_avg"], opt.state[p]["exp_avg"])
    with pytest.raises(ValueError, match="completed updates"):
        restore_optimizer(new_opt, new_lr, checkpoint, 2)


def test_joint_resume_rejects_training_changes_and_failed_validation(tmp_path, monkeypatch):
    import os
    import keypoint_joint_resume as jr

    src, out = tmp_path / "source", tmp_path / "next"
    for root in (src, out):
        (root / "data").mkdir(parents=True)
        (root / "paired").mkdir()
        for name in ("english.json", "paired/english.json", "initialization.json"):
            jr.write(root / name, {})
    jr.write(src / "data/config.json", dict(run=str(src), training=dict(seed=173)))
    cfg = dict(run=str(out), training=dict(seed=173, evaluation={"each_epoch": ["r2r_val_unseen"]}))
    jr.write(out / "data/config.json", cfg)
    jr.write(src / "runner.pid", os.getpid())
    jr.write(src / "fit-joint-02.exit", 0)
    jr.write(src / "r2r-joint-02.exit", 1)
    monkeypatch.setattr(jr, "load", lambda _: pytest.fail("read checkpoint before validation"))
    with pytest.raises(RuntimeError, match="r2r-joint-02.exit failed"):
        jr.resume(out, src / "joint-02", None, None, {}, {}, {}, {}, 12)
    cfg["training"]["seed"] += 1
    jr.write(out / "data/config.json", cfg)
    with pytest.raises(ValueError, match="configuration changed"):
        jr.check_inputs(src, out)
