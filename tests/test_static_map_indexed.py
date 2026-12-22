"""StaticMap-512 uses generated maps and dummy frozen text features for CI only."""

from dataclasses import replace
from types import SimpleNamespace
import copy
import os
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from cognitive_vln.static_map.data import graph, fit
from cognitive_vln.static_map.views import inputs
from cognitive_vln.static_map.config import DEFAULT, read_config, validate
from cognitive_vln.static_map.model import IndexedMapEncoder, DiagnosticHeads
from cognitive_vln.static_map.map_index import (
    build_index,
    validate_index,
)
from cognitive_vln.static_map.memory import load_memory
from cognitive_vln.static_map.inference import open_encoder
from cognitive_vln.static_map.evaluation import precision
from cognitive_vln.static_map.views import clean_view
from cognitive_vln.static_map.training import run
from cognitive_vln.static_map.targets import build_targets
from cognitive_vln.static_map.selection import best
from cognitive_vln.static_map.common import save, load, read, dump
from cognitive_vln.static_map.scoring import ranking


def setup(data=None, memory_dim=16):
    g, s, ids = fixture_graph(data)
    cfg = dict(
        DEFAULT["architecture"], hidden_dim=32, memory_dim=memory_dim, ffn_dim=128
    )
    return g, s, ids, IndexedMapEncoder(s, 8, cfg).eval(), DiagnosticHeads(s, 8, cfg)


def test_contract():
    assert read_config("configs/static_map_indexed.json") == DEFAULT
    a = DEFAULT["architecture"]
    assert (a["hidden_dim"], a["memory_dim"], a["edge_dim"], a["ffn_dim"]) == (
        512,
        512,
        256,
        2048,
    )
    assert a["graph_global_pairs"] == 6 and a["attention_scope"] == "whole_building"
    with pytest.raises(ValueError, match="architecture"):
        validate(dict(DEFAULT, architecture=dict(a, hidden_dim=256, memory_dim=256)))
    with pytest.raises(ValueError):
        validate(dict(DEFAULT, training=dict(DEFAULT["training"], masked_weight=0.5)))
    assert best([dict(epoch=i, validation=dict(clean_loss=1.0)) for i in (2, 1)]) == 1
    with pytest.raises(ValueError):
        best([dict(epoch=1, validation=dict(clean_loss=float("nan")))])


def test_deterministic_encoding_scope(monkeypatch):
    # FP32 exercises the CUDA context policy without allocating a GPU in CI.
    cuda = torch.device("cuda")
    previous = torch.get_deterministic_debug_mode()
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    try:
        torch.set_deterministic_debug_mode("warn")
        with torch.enable_grad(), precision(cuda, "fp32"):
            assert torch.get_deterministic_debug_mode() == 1
            assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
        with torch.no_grad(), precision(torch.device("cpu"), "fp32"):
            assert torch.get_deterministic_debug_mode() == 1
        for context in (torch.no_grad, torch.inference_mode):
            with pytest.raises(ValueError, match="bad graph"):
                with context(), precision(cuda, "fp32"):
                    assert torch.get_deterministic_debug_mode() == 2
                    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
                    raise ValueError("bad graph")
            assert torch.get_deterministic_debug_mode() == 1
            assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_batch_permutation():
    g, s, ids, model, _ = setup()
    model.inventory.fit(SimpleNamespace(split="train", graphs={"map": g}, schema=s))
    v = clean_view(g)
    i = build_index(g)
    assert not hasattr(v, "label") and not hasattr(v, "bucket")
    single = model(v, i)
    second = dict(g, text=g["text"] * 10)
    a, b = model.batch([(v, i), (clean_view(second), build_index(second))])
    torch.testing.assert_close(a.node_embeddings, single.node_embeddings)
    torch.testing.assert_close(
        b.node_embeddings, model(clean_view(second), i).node_embeddings
    )
    with pytest.raises(ValueError):
        model(replace(v, node_batch=torch.ones_like(v.kind)), i)
    with pytest.raises(ValueError):
        clean_view(dict(g, kind=g["kind"][:0]))
    perm = torch.arange(len(ids)).flip(0)
    edge_perm = torch.randperm(len(g["rel"]))
    changed = dict(g)
    for key in (
        "kind",
        "categorical",
        "text",
        "x",
        "valid",
        "coordinates",
        "decision_flags",
    ):
        changed[key] = g[key][perm]
    changed["edge"] = perm.argsort()[g["edge"][:, edge_perm]]
    changed["decision_edges"] = perm.argsort()[g["decision_edges"]]
    for key in ("rel", "e", "ev", "group"):
        changed[key] = g[key][edge_perm]
    n = model(clean_view(changed), build_index(changed))
    torch.testing.assert_close(
        n.node_embeddings, single.node_embeddings[perm], rtol=1e-5, atol=1e-5
    )


def test_region_metadata_cannot_change_flat_graph_inputs():
    from cognitive_vln.static_map.data import KINDS, RELATIONS
    from cognitive_vln.static_map.memory import same

    data = example_scene()
    before = graph(data)
    sem = data["semantic"]
    for key in ("regions", "region_groups", "relations"):
        del sem[key]
    for obj in sem["entities"].values():
        obj.pop("region")
    for v in data["geometry"]["nodes"].values():
        v.pop("regions")
        v["roles"] = ["region_transition"]
    sem["portals"]["p"].pop("connections")
    for e in data["decision_graph"]["edges"].values():
        e["events"] = ["region_transition"]
    after = graph(data)
    assert "region" not in KINDS and "membership" not in RELATIONS
    assert same(before, after)
    assert not set(after["ids"]) & {"r", "other"}


def test_gradients_and_head_isolation():
    g, _, ids, model, h = setup()
    m = model(clean_view(g), build_index(g))
    pairs = torch.tensor([[0], [1]])
    assert set(vars(m)) == {"node_embeddings"}
    assert not hasattr(model, "category") and not hasattr(h, "hierarchical")
    for y, mod in [
        (h.category(m.node_embeddings), model.output),
        (m.node_embeddings[ids.index("approach:s0:0")], model.blocks[0].full),
        (m.node_embeddings[ids.index("s0")], model.blocks[0].graph),
    ]:
        model.zero_grad()
        y.flatten()[0].backward(retain_graph=True)
        assert any(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert (
            h.link_score(m.node_embeddings, pairs, torch.tensor([1])).dtype
            == torch.float32
        )
    for positive in (torch.tensor([[True, False]]), torch.tensor([[False, True]])):
        rank = ranking(torch.ones(1, 2), positive)
        assert (
            rank["strict_top1"] == 0
            and rank["expected_top1"] == 0.5
            and rank["tie_rate"] == 1
        )


def test_flat_index_rejects_corrupt_endpoints_and_unexpected_fields():
    g, _, ids = fixture_graph()
    idx = build_index(g)
    validate_index(g, idx)
    assert set(idx) == {"object_approach_index"}
    with pytest.raises(ValueError):
        validate_index(g, dict(idx, region_rows=torch.tensor([])))
    broken = g["edge"].clone()
    broken[0, 0] = ids.index("s0")
    with pytest.raises(ValueError, match="endpoint type"):
        build_index(dict(g, edge=broken))


def prepared(tmp_path, monkeypatch):
    from cognitive_vln.static_map.data import SPLITS, describe
    from cognitive_vln.static_map.text import CHECKPOINTS, DESCRIPTIONS

    data = example_scene()
    data["semantic"]["entities"]["s2"]["targets"] = []
    data["semantic"]["entities"]["s0"]["targets"].append(
        dict(node="g1", kind="near_landmark")
    )
    data["semantic"]["regions"]["other"]["entities"] = ["s0"]
    raw = graph(data)
    maps, splits, rows = {}, {}, {}
    (tmp_path / "graphs").mkdir()
    for split, (folder, _) in list(SPLITS.items()):
        monkeypatch.setitem(SPLITS, split, (folder, 1))
        scene = f"map_{split}"
        splits[split] = [scene]
        maps[scene] = describe(raw)
        rows[scene] = dict(ids=raw["ids"], text_index=torch.arange(len(raw["ids"])))
        save(
            tmp_path / "graphs" / f"{scene}.pt",
            dict(**raw, source=dict(scene=scene, split=split)),
        )
    dump(tmp_path / "audit.json", dict(splits=splits, maps=maps, fit_split="train"))
    dump(tmp_path / "schema.json", fit([raw]))
    dump(tmp_path / "descriptions.json", DESCRIPTIONS)
    save(tmp_path / "text_index.pt", dict(texts=raw["texts"], rows=rows))
    name = "neobert"
    repo, rev = CHECKPOINTS[name]
    save(
        tmp_path / "neobert.pt",
        dict(
            metadata=dict(
                checkpoint=repo,
                revision=rev,
                dimension=8,
                frozen=True,
                pooling="attention mask mean excluding special tokens",
                normalization="L2",
            ),
            vectors=torch.randn(len(raw["ids"]), 8),
            gallery=torch.randn(len(DESCRIPTIONS), 8),
        ),
    )
    return raw


def tiny_graph_layers(cfg, monkeypatch):
    # Keep the actual export width, and shrink internal synthetic CI graphs only.
    from cognitive_vln.static_map.config import ARCH

    for key, value in dict(hidden_dim=32, ffn_dim=128).items():
        monkeypatch.setitem(ARCH, key, value)
        cfg["architecture"][key] = value


def test_single_run(tmp_path, monkeypatch):
    raw = prepared(tmp_path, monkeypatch)
    cfg = copy.deepcopy(DEFAULT)
    cfg["training"].update(epochs=2, precision="fp32")
    tiny_graph_layers(cfg, monkeypatch)
    out = tmp_path / "run"
    run(tmp_path, out, cfg, "cpu", train_only=True)
    assert not (out / "evaluation_test.json").exists()
    with pytest.raises(ValueError, match="resume"):
        run(
            tmp_path,
            out,
            dict(cfg, training=dict(cfg["training"], seed=5)),
            "cpu",
            True,
        )
    with pytest.raises(ValueError, match="Incomplete"):
        run(
            tmp_path,
            out,
            dict(cfg, training=dict(cfg["training"], epochs=3)),
            "cpu",
            export_only=True,
        )
    run(tmp_path, out, cfg, "cpu", export_only=True)
    assert read(out / "export_manifest.json")["memory_dim"] == 512
    metrics = read(out / "evaluation_test.json")["metrics"]
    assert "topology" not in metrics and metrics["object_category"]["n"] == 5
    d = load_memory(out / "memories/map_test.pt")
    assert not any("region" in k for k in d.data)
    assert d.get_object_approaches(["s2"])["rows"] == []
    assert len(d.get_object_approaches(["s0"])["rows"]) == 2
    with pytest.raises(KeyError):
        d.get_node_records(["unknown"])
    with pytest.raises(ValueError):
        load_memory(out / "memories/map_test.pt", dict(scene="wrong"))
    assert "region_content" not in d.data and "region_topology" not in d.data
    z = d.data["node_embeddings"]
    assert (
        read(out / "export_manifest.json")["files"]["map_test"]["vector_bytes"]
        == z.nbytes
    )
    torch.testing.assert_close(d.get_node_records(raw["ids"])["node_embeddings"], z)
    assert torch.equal(raw["x"][:, :3], d.data["coordinates"])
    assert torch.equal(raw["x"][:, 3:6], d.data["sizes"])
    assert torch.equal(raw["edge"], d.data["edge_references"]["edge"])
    dummy = tmp_path / "older.pt"
    save(dummy, dict(format_version="static-map-memory-h3-v1"))
    with pytest.raises(ValueError):
        load_memory(dummy)
    enc = open_encoder(out / "encoder_only.pt")
    raw["source"] = dict(scene="map_test", split="test")
    cache = load(tmp_path / "neobert.pt")
    again = enc.encode_graph(
        raw,
        cache["vectors"],
        cache["metadata"],
        raw["ids"],
        raw["texts"],
        dict(check=1),
    )
    torch.testing.assert_close(again["node_embeddings"], d.data["node_embeddings"])


def test_interrupted_resume_matches(tmp_path, monkeypatch):
    from cognitive_vln.static_map import training

    prepared(tmp_path, monkeypatch)
    cfg = copy.deepcopy(DEFAULT)
    tiny_graph_layers(cfg, monkeypatch)
    cfg["training"].update(epochs=3)
    out = tmp_path / "retry"
    run(tmp_path, tmp_path / "reference", cfg, "cpu", train_only=True)
    original = training.train_epoch

    def stop(*args):
        if args[-1] == 2:
            raise InterruptedError
        return original(*args)

    monkeypatch.setattr(training, "train_epoch", stop)
    with pytest.raises(InterruptedError):
        run(tmp_path, out, cfg, "cpu", train_only=True)
    monkeypatch.setattr(training, "train_epoch", original)
    run(tmp_path, out, cfg, "cpu", True, True)
    for key in ["encoder", "heads"]:
        a = load(out / "last.pt")[key]
        b = load(tmp_path / "reference/last.pt")[key]
        for k in a:
            assert torch.equal(a[k], b[k])


def test_no_region_export(tmp_path):
    from cognitive_vln.static_map.memory import export_memory, verify
    from cognitive_vln.static_map.evaluation import one, describe, predictions

    data = example_scene(False)
    data["semantic"]["regions"].clear()
    for r in data["geometry"]["nodes"].values():
        r["regions"] = []
    for r in data["semantic"]["entities"].values():
        r["region"] = None
    g, s, ids, model, head = setup(data, memory_dim=512)
    g["eval_label"] = g["label"]
    i = build_index(g)
    t = build_targets(g, DEFAULT["training"], 1)
    m, t, total, terms, counts, p = one(
        model, head, g, i, t, DEFAULT, torch.ones(len(s["labels"])), torch.device("cpu")
    )
    metrics = describe(predictions(head, m, t, p, g, s), len(s["labels"]))
    assert metrics["object_category"]["n"] == 5
    assert set(terms) == set(counts) == set(DEFAULT["loss_weights"])
    assert not any("region" in k for k in terms)
    total.backward()
    raw = graph(data)
    raw["source"] = dict(scene="example")
    record = export_memory(
        m,
        raw,
        i,
        dict(
            scene="example",
            memory_dim=512,
            map_hash="a",
            schema_hash="b",
            config_hash="c",
            text_contract_hash="d",
            checkpoint_hash="e",
        ),
    )
    path = tmp_path / "map.pt"
    save(path, record)
    d = load_memory(path)
    assert verify(d, record)["nodes"] == len(ids)
    assert d.get_node_records([])["node_embeddings"].shape == (0, 512)
    import subprocess, sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from cognitive_vln.static_map.memory import load_memory
d=load_memory(sys.argv[1])
assert not any('region' in k for k in d.data)
assert 'cognitive_vln.static_map.model' not in sys.modules
assert 'cognitive_vln.static_map.text' not in sys.modules
""",
            str(path),
        ],
        check=True,
    )


def example():
    nodes = {
        f"g{i}": dict(position=[float(i), 0, 0], floor=0, regions=["r"])
        for i in range(6)
    }
    edges = {
        f"{a}:{b}": {
            "from": f"g{a}",
            "to": f"g{b}",
            "length_m": 1,
            "status": "geometry_verified",
        }
        for i in range(5)
        for a, b in [(i, i + 1), (i + 1, i)]
    }
    entities = {
        f"s{i}": dict(
            name="chair",
            category="chair",
            position=[i, 1, 1],
            region="r",
            anchor=f"g{i}",
            aliases=["seat"],
            landmark_extent=dict(size_xyz_m=[1, 2, 3]),
            targets=[dict(node=f"g{i}", kind="near_landmark")],
        )
        for i in range(5)
    }
    sem = dict(
        entities=entities,
        portals={},
        relations={},
        region_groups={},
        regions={"r": dict(category="room", nodes=list(nodes))},
    )
    return dict(
        schema_version=7,
        settings=dict(geometry_mode="official_navmesh"),
        source=dict(object_label_source="official_mp3d"),
        semantic=sem,
        geometry=dict(nodes=nodes, edges=edges),
        decision_graph=dict(
            nodes=["g0", "g2"],
            base_nodes=["g0"],
            object_nodes=["g2"],
            edges={
                "g0>g2": dict(
                    {"from": "g0", "to": "g2"},
                    geometry_edges=["0:1", "1:2"],
                    length_m=2.0,
                    events=[],
                )
            },
        ),
    )


def example_scene(portal=True):
    data = example()
    data["semantic"]["regions"]["other"] = dict(category="room", nodes=[])
    if portal:
        data["semantic"]["portals"]["p"] = dict(connections=["r", "other"], anchors=[])
    return data


def fixture_graph(data=None):
    torch.manual_seed(43)
    raw = graph(data or example_scene())
    schema = fit([raw])
    schema.update(
        object_labels=["chair"], object_to_label=[schema["labels"].index("chair")]
    )
    g = inputs(raw, schema, torch.randn(len(raw["ids"]), 8))
    return g, schema, raw["ids"]


def test_distance_negatives_exclude_all_true_links():
    from cognitive_vln.static_map.candidates import Pools

    g, _, _ = fixture_graph()
    pool = Pools(g)
    sample = pool.distance_candidates(torch.arange(len(g["rel"])), 24)
    assert len(sample["positive"]) > 0
    for (a, b), r, hit in zip(
        sample["pairs"].T.tolist(),
        sample["relation"].tolist(),
        sample["positive"].tolist(),
    ):
        assert (b in pool.known[a, r]) == hit


def test_training_draws_replay_and_reuse():
    from cognitive_vln.static_map import targets
    from cognitive_vln.static_map.candidates import Pools

    data = example_scene()
    g, _, _ = fixture_graph(data)
    settings = dict(DEFAULT["training"], pair_budget=16)
    fixed = build_targets(g, settings, 173)
    saved = copy.deepcopy(fixed)
    pool = Pools(g)

    def draw(seed):
        return targets.sample_targets(g, fixed, settings, seed, pool)

    a, b = draw(174), draw(175)
    assert len(a["edges"].unique()) == 16
    assert set(g["rel"][a["edges"]].tolist()) == set(g["rel"].tolist())
    assert a["local"] is fixed["local"]
    assert set(a["edges"].tolist()) != set(b["edges"].tolist())
    for k in ("random", "instance_pairs"):
        assert not torch.equal(a[k]["pairs"], b[k]["pairs"])
    torch.testing.assert_close(a, draw(174))
    torch.testing.assert_close(saved, fixed)


def test_physical_metrics_and_sampling_support():
    from cognitive_vln.static_map.evaluation import (
        predictions,
        describe,
    )

    g, s, _, enc, head = setup()
    g["eval_label"] = g["label"]
    idx = build_index(g)
    t = build_targets(g, dict(DEFAULT["training"], pair_budget=12), 173)
    m = enc(clean_view(g), idx)
    p = head.predict(m.node_embeddings, g["edge"][:, t["edges"]])
    p["x"] = g["x"] + torch.tensor(2.0) / torch.tensor(s["x"]["std"])
    p["relative"] = g["e"][t["edges"], :4] + torch.tensor(
        [1.0, 2.0, 3.0, 4.0]
    ) / torch.tensor(s["e"]["std"][:4])
    x = predictions(head, m, t, p, g, s)
    report = describe(x, len(s["labels"]))
    assert report["object_size"]["y"] == dict(n=5, mae_m=2.0)
    assert report["relative_geometry"]["distance"]["mae_m"] == pytest.approx(4.0)
    assert report["relative_position"]["euclidean_3d_m"] == pytest.approx(14**0.5)
    assert report["position_by_kind"]["approach"]["n"] == 5
    assert sum(v["sampled"] for v in report["by_relation"].values()) == 12
    assert report["edge_sampling"]["coverage"] == pytest.approx(12 / len(g["rel"]))
    assert (
        sum(v["random"]["n"] for v in report["by_relation"].values())
        == report["random"]["n"]
    )


def test_require_current_navigation_export(tmp_path):
    from cognitive_vln.semantic.navigation_protocol import (
        NAVIGATION_POLICIES,
        OFFICIAL_PROTOCOL,
    )
    from cognitive_vln.static_map.data import read_graph

    path = tmp_path / "map.json"
    scene = example_scene()
    scene["source"].update(
        **NAVIGATION_POLICIES,
        training_map_protocol=OFFICIAL_PROTOCOL,
        scene="mp3d/s/s.glb",
        dataset_split="train",
        official_training_only=True,
    )
    dump(path, scene)
    read_graph(path, "s", "train")
    for field in (*NAVIGATION_POLICIES, "training_map_protocol"):
        dump(path, dict(scene, source={**scene["source"], field: "obsolete"}))
        with pytest.raises(ValueError, match="split provenance"):
            read_graph(path, "s", "train")


def test_prepare_new_root(tmp_path, monkeypatch):
    from cognitive_vln.static_map import data

    out = tmp_path / "new" / "prepared"
    monkeypatch.setattr(
        data, "manifests", lambda _: ({"train": ["s"]}, {"s": (None, None)})
    )

    def stop(*args):
        assert (out / "graphs").is_dir()
        raise InterruptedError

    monkeypatch.setattr(data, "read_graph", stop)
    with pytest.raises(InterruptedError):
        data.prepare(tmp_path, out)


def test_decision_graph_preserves_directions_and_conditions_contents():
    g, _, ids, model, _ = setup()
    assert g["decision_flags"][ids.index("g0")].tolist() == [True, False]
    assert g["decision_flags"][ids.index("g2")].tolist() == [False, True]
    assert g["decision_edges"].tolist() == [[ids.index("g0")], [ids.index("g2")]]
    view, index = clean_view(g), build_index(g)
    result = model(view, index)
    other = model(replace(view, decision_flags=view.decision_flags.flip(1)), index)
    assert not torch.equal(result.node_embeddings, other.node_embeddings)
    result.node_embeddings[:, 0].sum().backward()
    assert model.role.weight.grad.norm() > 0
    assert model.decision_edge.weight.grad.norm() > 0
    with pytest.raises(ValueError, match="Invalid decision topology"):
        model(replace(view, decision_flags=view.decision_flags & False), index)
    bad = example()
    edge = bad["decision_graph"]["edges"]["g0>g2"]
    edge["geometry_edges"].reverse()
    with pytest.raises(ValueError, match="Disconnected decision edge"):
        graph(bad)
    edge["geometry_edges"].reverse()
    edge["length_m"] += 1
    with pytest.raises(ValueError, match="Inconsistent decision"):
        graph(bad)


def test_semantics_are_per_object_and_fit_only_on_train():
    g, schema, ids, model, _ = setup()
    # Five objects with identical input text.
    g["text"][[ids.index(f"s{j}") for j in range(5)]] = 1.0
    branch = model.inventory
    data = SimpleNamespace(split="val_unseen", graphs={"tiny": g}, schema=schema)
    with pytest.raises(ValueError, match="training maps"):
        branch.fit(data)
    data.split = "train"
    branch.fit(data)
    assert branch.active.sum() == 1
    with torch.no_grad():
        branch.context[-1].weight.zero_()
        branch.context[-1].bias.zero_()
    index = build_index(g)
    view = clean_view(g)
    first = model(view, index)
    unknown = dict(g, label=torch.full_like(g["label"], -1))
    second = model(clean_view(unknown), index)
    assert torch.equal(first.node_embeddings, second.node_embeddings)
    local = torch.zeros(len(ids), 32)
    signal = branch(view, local)
    rows = [ids.index(f"s{j}") for j in range(5)]
    assert signal[rows].norm(dim=1).gt(0).all()
    assert not signal[[ids.index("g0")]].any()
    assert not branch(replace(view, text=-view.text), local).any()


def test_global_attention_reaches_disconnected_node_without_new_edges():
    data = example_scene()
    data["semantic"]["portals"]["p"]["position"] = [40.0, 0.0, 0.0]
    items = data["semantic"]["entities"]
    for j in range(5, 27):
        items[f"s{j}"] = dict(items["s4"], position=[j, 1, 1])
    g, _, ids, enc, _ = setup(data)
    target = ids.index("p")
    rows = [ids.index(f"s{j}") for j in range(27)]
    view = clean_view(g)
    assert not (view.edge_index == target).any()
    text = view.text.clone().requires_grad_()
    xyz = view.coordinates.clone().requires_grad_()
    idx = build_index(g)
    mem = enc(replace(view, text=text, coordinates=xyz), idx)
    grad, dxyz = torch.autograd.grad(mem.node_embeddings[target, 0], (text, xyz))
    for sensitivity in [grad, dxyz]:
        assert torch.isfinite(sensitivity).all()
        assert (sensitivity[rows].norm(dim=1) > 0).all()
    assert not (view.edge_index == target).any()
    with torch.no_grad():
        for layer in enc.blocks:
            layer.full.attn_scale.zero_()
    disconnected = enc(replace(view, text=text), idx)
    grad = torch.autograd.grad(disconnected.node_embeddings[target, 0], text)[0]
    assert not grad[rows].any()


def test_rotary_geometry_translation_and_missing_fields():
    from cognitive_vln.static_map.spatial import RotaryXYZ, rotate

    pos = RotaryXYZ(8)
    xyz = torch.randn(5, 3)
    valid = torch.ones_like(xyz, dtype=torch.bool)
    q, k = torch.randn(2, 3, 5, 8)

    def scores(points):
        phase = pos(points, valid)
        return rotate(q, phase) @ rotate(k, phase).transpose(-1, -2)

    torch.testing.assert_close(
        scores(xyz), scores(xyz + torch.tensor([5.0, 1.0, -3.0]))
    )
    valid[1] = False
    xyz[1] = torch.nan
    assert torch.isfinite(scores(xyz)).all()
    torch.testing.assert_close(rotate(q, pos(xyz, valid))[:, 1], q[:, 1])


def test_all_node_attention_matches_dense_reference():
    from cognitive_vln.static_map.spatial import GlobalBlock, RotaryXYZ, rotate

    cfg = dict(DEFAULT["architecture"], hidden_dim=32, ffn_dim=128)
    torch.manual_seed(10)
    block = GlobalBlock(cfg).eval()
    x = torch.randn(13, 32)
    pos = RotaryXYZ(4)(torch.randn(13, 3), torch.ones(13, 3, dtype=torch.bool))
    q, k, v = (
        block.qkv(block.norm(x)).reshape(13, 3, 8, 4).permute(1, 2, 0, 3).unbind(0)
    )
    q, k = rotate(block.q_norm(q), pos), rotate(block.k_norm(k), pos)
    weights = (q @ k.transpose(-1, -2) / 2).softmax(-1)
    update = (weights @ v).transpose(0, 1).reshape_as(x)
    y = x + block.out(update) * block.attn_scale
    torch.testing.assert_close(block(x, pos), y + block.ffn_scale * block.ffn(y))
