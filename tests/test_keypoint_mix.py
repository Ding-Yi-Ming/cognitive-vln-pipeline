"""Joint training isolation, route interpretation and exposure guarantees."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest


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
    raw = km.GraphInputs(c, "s")
    assert raw.d.keys().isdisjoint(excluded)
    monkeypatch.setattr(km, "static_source", lambda _: {"run_id": "other"})
    with pytest.raises(ValueError, match="Stale graph"):
        km.GraphInputs(c, "s")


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
    new = {i: demo(i, "core") for i in [f"gemini/core/{n}" for n in range(17)]}
    for epoch in range(1,9):
        current = epoch_pools(pools, variants, tasks, epoch, gemini=new)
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
        if epoch == 4:
            assert all(seen[i] == 1 for i in tasks if i.startswith("scale/"))
    assert all(seen[i] == 2 for i in new)
    assert all(seen[i] == (2 if i.startswith("scale/") else 1) for i in tasks)
    assert all(seen[i] == 8 and seen[d.eid] == 2 for i,d in variants.items())


def test_packing_frozen_words_keeps_each_token_and_label():
    import torch
    from keypoint_mixed_data import packed_words

    data = [(i, torch.full((i % 7 + 1, 5), i / 32, dtype=torch.bfloat16)) for i in range(529)]
    result = list(packed_words(iter(data), "cpu"))
    assert len(data) == len(result)
    for (i, before), (j, after) in zip(data, result, strict=True):
        assert i == j and before.dtype == after.dtype and torch.equal(before, after)
    with pytest.raises(ValueError, match="feature precision"):
        list(packed_words([data[0], (1, data[1][1].float())], "cpu"))


def test_gemini_rotation_is_complete_and_spreads_rewordings_across_the_boundary():
    from keypoint_mixed_data import gemini_pass

    demos = {}
    for s in ("A", "B"):
        for k, count in enumerate((1, 3, 4, 6, 9)):
            for n in range(count):
                i = f"gemini/{s}/{k}/{n}"
                demos[i] = SimpleNamespace(eid=i, scene=s, route=(0, k+1))
    parts = [gemini_pass(demos, e) for e in range(4, 8)]
    assert Counter(i for p in parts for i in p) == Counter(demos.keys())
    assert gemini_pass(dict(reversed(list(demos.items()))), 8) == parts[0]
    for s in ("A", "B"):
        counts = [Counter(d.route for d in p.values() if d.scene == s) for p in parts]
        assert max(c.total() for c in counts) - min(c.total() for c in counts) <= 1
        for r in set.union(*map(set, counts)):
            assert max(c[r] for c in counts) - min(c[r] for c in counts) <= 1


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


def test_fixed_schedule_feedback_does_not_replay_or_count_as_demonstration():
    import train_k4 as k

    rows = [dict(phase="joint", tag=f"joint-{i:02d}", r2r=unseen_rollout(n),
                 training={"exposure": {}})
            for i, n in enumerate([454, 674, 764, 814], 1)]
    rows[-1]["training"]["exposure"].update(dagger={"states": 38134}, rollouts_per_instruction=4)
    for i in range(5, 10):
        status = k.training_status(rows, "joint")
        assert status["epochs"] + 1 == i and status["best"] == "joint-04"
        assert status["stage_epochs"] == i - 5 and status["next_stage"] == "demonstration"
        rows.append(dict(phase="joint", tag=f"joint-{i:02d}", r2r=unseen_rollout(812),
                         training={"exposure": {"stage": status["next_stage"]}}))
    assert k.training_status(rows, "joint")["next_stage"] == "recovery"
    del rows[-1]["training"]["exposure"]["stage"]
    with pytest.raises(ValueError, match="Missing supervision stage"):
        k.training_status(rows, "joint")


def test_joint_plateaus_advance_training_without_resetting_selection():
    import train_k4 as k

    rows = []
    def complete(n):
        status = k.training_status(rows, "joint")
        assert not status["stop"]
        rows.append(dict(phase="joint", tag=f"joint-{len(rows)+1:02d}", r2r=unseen_rollout(n),
                         training={"exposure": {"stage": status["next_stage"]}}))
        return k.training_status(rows, "joint")

    for score in (454, 674, 764, 790, 790, 795, 799, 795, 799, 798, 791):
        assert complete(score)["next_stage"] == "demonstration"
    assert complete(799)["next_stage"] == "recovery"
    for score in (791, 793, 795, 799):
        assert complete(score)["next_stage"] == "recovery"
    assert complete(798)["next_stage"] == "feedback"
    for score in (790, 795, 809, 800, 808, 801, 808):
        assert not complete(score)["stop"]
    state = complete(809)
    assert state["stop"] and state["stage_epochs"] == 8 and state["best"] == "joint-20"
    rows[-1]["training"]["exposure"]["stage"] = "recovery"
    with pytest.raises(ValueError, match="transition"):
        k.training_status(rows, "joint")


@pytest.mark.parametrize("stage", ["demonstration", "recovery", "feedback"])
def test_supervision_for_each_joint_stage(stage, monkeypatch):
    import train_keypoint_mix as mix

    feedback = dict(sources=["r2r", "rxr"], rollouts=4)
    pools = {s: SimpleNamespace() for s in ("r2r", "rxr", "geometry")}
    calls = []
    def collect(*args, sample_continuations):
        calls.append(sample_continuations)
        return {"collected": 3}
    monkeypatch.setattr(mix.keypoint_dagger, "aggregate", collect)
    exposure = {}
    sources = mix.prepare_supervision(stage, feedback, exposure, None, None, [{}], 4,
                                      None, None, {}, pools, None)
    assert exposure["stage"] == stage
    assert calls == {"demonstration": [], "recovery": [False], "feedback": [True]}[stage]
    assert ("dagger" in exposure) == (stage != "demonstration")
    assert ("collection_seconds" in exposure) == (stage != "demonstration")
    assert sources == ({"r2r", "rxr"} if stage == "feedback" else set())
    assert {s for s, p in pools.items() if getattr(p, "feedback_rollouts", None) == 4} == sources


@pytest.mark.parametrize("finish", [False, True])
def test_staged_plateau_skips_next_fit_and_still_verifies(tmp_path, monkeypatch, finish):
    import train_keypoint_mix as mix

    stages = ("demonstration",) if finish else mix.k.JOINT_STAGES
    folder = tmp_path / "epoch-updates" / f"joint-{1+5*len(stages):02d}"
    folder.mkdir(parents=True)
    if finish:
        (folder / "finish-after-validation").touch()
    rows = [dict(phase="joint", tag=f"joint-{i:02d}", r2r=unseen_rollout(n),
                 training={"exposure": {"stage": stages[max(0, i-2)//5]}})
            for i, n in enumerate([991] + [990]*5*len(stages), 1)]
    config = dict(training=dict(learning_rates={}, feedback={}))
    monkeypatch.setattr(mix.keypoint_epoch, "setup_root", lambda root: folder)
    monkeypatch.setattr(mix, "setup", lambda *a, **kw: (config,) + (None,)*9)
    monkeypatch.setattr(mix, "supplement", lambda *a: ({}, set()))
    monkeypatch.setattr(mix.keypoint_epoch, "resume_epoch", lambda *a: (rows, None, None))
    monkeypatch.setattr(mix, "epoch_pools", lambda *a, **kw: pytest.fail("unexpected extra epoch"))
    calls = []
    monkeypatch.setattr(mix, "final_evaluation", lambda *args, finish: calls.append((args[-1], finish)))
    mix.run(tmp_path, None, None)
    assert calls == [(rows, finish)] and not (tmp_path / f"joint-{len(rows)+1:02d}").exists()
    assert mix.read(tmp_path / "joint.exit") == mix.read(tmp_path / "verify.exit") == 0


def test_joint_rejects_unintended_feedback_and_incomplete_corrections():
    from train_keypoint_mix import check_supervision

    stats = dict(by_source={"r2r": {}}, feedback={}, paired_starts={})
    check_supervision(dict(stage="demonstration"), stats)
    exposure = dict(stage="recovery", dagger={"states": 7})
    with pytest.raises(ValueError, match="count"):
        check_supervision(exposure, stats)
    stats["by_source"]["r2r"]["dagger_states"] = 7
    check_supervision(exposure, stats)
    stats["feedback"]["attempts"] = 32
    with pytest.raises(ValueError, match="before feedback"):
        check_supervision(exposure, stats)
    exposure["stage"] = "feedback"
    with pytest.raises(ValueError, match="Missing"):
        check_supervision(exposure, stats)
    stats["paired_starts"]["near"] = 4
    check_supervision(exposure, stats)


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
    cfg["training"].update(patience=5)
    jr.write(out / "data/config.json", cfg)
    jr.check_inputs(src, out)
    cfg["training"]["seed"] += 1
    jr.write(out / "data/config.json", cfg)
    with pytest.raises(ValueError, match="configuration changed"):
        jr.check_inputs(src, out)
