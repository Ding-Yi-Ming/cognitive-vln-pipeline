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
    DERIVED,
    DIRECT,
    ANCHOR,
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
    assert (a["local_layers"], a["region_layers"], a["local_refine_layers"]) == (
        4,
        4,
        1,
    )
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
    v = clean_view(g)
    i = build_index(g)
    assert not hasattr(v, "label") and not hasattr(v, "bucket")
    single = model(v, i)
    second = dict(g, text=g["text"] * 10)
    a, b = model.batch([(v, i), (clean_view(second), build_index(second))])
    torch.testing.assert_close(a.node_embeddings, single.node_embeddings)
    torch.testing.assert_close(
        b.region_content, model(clean_view(second), i).region_content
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
        "centroid",
        "base_region",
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
    for j, r in enumerate(n.region_rows):
        torch.testing.assert_close(
            n.region_topology[j],
            single.region_topology[single.region_rows == perm[r]][0],
            rtol=1e-5,
            atol=1e-5,
        )


def test_ownership_counts_and_topology():
    data = example_scene(False)
    sem = data["semantic"]
    sem["regions"]["other"].update(entities=["s0"], anchors=["g0"])
    sem["region_groups"]["parent"] = dict(category="group")
    for r in sem["regions"].values():
        r["parent_region"] = "parent"
    sem["entities"]["s1"]["region"] = None
    g, s, ids, model, _ = setup(data)
    j = (g["edge"][0] == ids.index("s0")).nonzero()[0, 0]
    for k in ("edge", "rel", "ev", "e"):
        g[k] = torch.cat(
            [g[k], g[k][:, j : j + 1] if k == "edge" else g[k][j : j + 1]],
            dim=1 if k == "edge" else 0,
        )
    i = build_index(g)
    t = build_targets(g, i, s, DEFAULT["training"], 173)
    assert t["region"]["counts"].flatten().tolist() == [4, 1, 0]
    assert not t["region"]["presence_valid"][2].any()
    assert t["region_pairs"]["bucket"].tolist() == [4]
    assert (
        i["region_parent_index"].size(1) == 2 and i["region_passage_index"].numel() == 0
    )
    assert ids.index("s1") in i["unassigned_node_rows"]
    assert {DIRECT, ANCHOR, DERIVED} <= set(i["region_member_source"].tolist())
    assert i["node_region_ptr"].diff()[ids.index("approach:s0:0")] == 2
    with pytest.raises(ValueError):
        validate_index(g, dict(i, region_member_rows=i["region_member_rows"].flip(0)))
    assert torch.isfinite(model(clean_view(g), i).region_content).all()


def test_gradients_and_head_isolation():
    g, s, ids, model, h = setup()
    m = model(clean_view(g), build_index(g))
    assert torch.equal(m.node_embeddings[m.region_rows], m.region_content)
    pairs = torch.tensor([[0], [1]])
    (c, _), t = h.hierarchical(m, pairs)
    (other, _), _ = h.hierarchical(
        replace(m, region_topology=m.region_topology * 0), pairs
    )
    torch.testing.assert_close(c, other)
    torch.testing.assert_close(
        t, h.hierarchical(replace(m, region_content=m.region_content * 0), pairs)[1]
    )
    for y, mod in [
        (c, model.content_output),
        (t, model.topology_output),
        (m.node_embeddings[ids.index("approach:s0:0")], model.region_topology_encoder),
        (m.node_embeddings[ids.index("s0")], model.region_content_encoder),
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


@pytest.mark.parametrize("with_portal", [True, False])
def test_navigation_layout_preserves_trainable_encoder(monkeypatch, with_portal):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from keypoint_layout import SceneLayout

    graph, _, _, model, _ = setup(example_scene(with_portal))
    view, index = clean_view(graph), build_index(graph)
    layout = SceneLayout(view, index, model.passage.steps)

    def run(encode):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(173)
        m = encode()
        loss = sum(t.square().sum() for t in
                   (m.node_embeddings, m.region_content, m.region_topology))
        loss.backward()
        return vars(m), {k: p.grad for k, p in model.named_parameters()}

    # Keep one layout across dropout, weight changes, and gradient passes.
    for training in (False, True):
        model.train(training)
        reference = run(lambda: model(view, index))
        actual = run(lambda: layout.encode(model))
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        with torch.no_grad():
            model.local_output[1].bias.add_(0.25)


def test_graph_message_layout_guards_reduction_order(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from keypoint_layout import GraphMessages

    assert not GraphMessages.short_rows(torch.empty(0, dtype=torch.long))
    assert GraphMessages.short_rows(torch.arange(62) % 2)
    assert not GraphMessages.short_rows(torch.arange(63) % 2)


@pytest.mark.parametrize("count, training, calls", [(24000, True, 0), (24001, True, 1), (24001, False, 0)])
def test_row_messages_preserve_encoder_checkpoint_boundaries(monkeypatch, count, training, calls):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import keypoint_layout as layout

    messages = layout.GraphMessages(torch.arange(count).repeat(2, 1))
    messages.rowwise = True
    encoder = SimpleNamespace(training=training, blocks=[object()])
    checkpoints = []

    def record(function, *args, use_reentrant):
        assert not use_reentrant
        checkpoints.append(args[0])
        return function(*args)

    monkeypatch.setattr(layout, "checkpoint", record)
    monkeypatch.setattr(messages, "block", lambda block, h, attr: h + attr)
    assert messages.local(encoder, 2, 3) == 5
    assert len(checkpoints) == calls


@pytest.mark.parametrize("train", [False, True])
def test_row_message_attention_matches_pinned_block(monkeypatch, train):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from keypoint_layout import GraphMessages

    _, _, _, model, _ = setup()
    layer = model.local_encoder.blocks[0].train(train)
    # Repeated unsorted destinations, an isolated node and asymmetric links.
    edges = torch.tensor([[1, 0, 2, 0, 3, 1, 2], [3, 1, 1, 3, 0, 0, 3]])
    graph = GraphMessages(edges)
    graph.rowwise = True  # Also exercise the optimized math in CPU-only CI.
    h = torch.randn(5, layer.norm.normalized_shape[0], requires_grad=True)
    f = torch.randn(edges.size(1), layer.attention.lin_edge.in_channels, requires_grad=True)
    params = [p for p in layer.parameters() if p.requires_grad]

    def run(forward):
        torch.manual_seed(137)
        y = forward()
        grads = torch.autograd.grad(y.square().sum(), (h, f, *params))
        return y, grads, torch.get_rng_state()

    ref = run(lambda: layer(h, edges, f))
    actual = run(lambda: graph.block(layer, h, f))
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)


def test_empty_groups_and_roomless():
    data = example_scene(False)
    for empty in [False, True]:
        if empty:
            data["semantic"]["regions"].clear()
            for r in data["geometry"]["nodes"].values():
                r["regions"] = []
            for r in data["semantic"]["entities"].values():
                r["region"] = None
        g, s, ids, model, h = setup(data)
        i = build_index(g)
        m = model(clean_view(g), i)
        assert torch.isfinite(m.node_embeddings).all()
        if empty:
            assert m.region_content.shape == m.region_topology.shape == (0, 16)
            assert len(i["unassigned_node_rows"]) == len(ids)
        else:
            assert not m.content_valid[1].any()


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
    assert (
        read(out / "evaluation_test.json")["metrics"]["topology"]["base_base"]["n"] == 1
    )
    d = load_memory(out / "memories/map_test.pt")
    assert d.get_region_members(["r", "other"], ["object"])["rows"] == [
        raw["ids"].index("s" + str(j)) for j in range(5)
    ]
    assert len(d.get_region_members(["r", "other"], ["object"], False)["rows"]) == 6
    assert d.get_object_approaches(["s2"])["rows"] == []
    assert len(d.get_object_approaches(["s0"])["rows"]) == 2
    assert d.get_region_passages(["other"])["node_ids"] == ["p"]
    with pytest.raises(KeyError):
        d.get_node_records(["unknown"])
    with pytest.raises(ValueError):
        load_memory(out / "memories/map_test.pt", dict(scene="wrong"))
    assert torch.equal(raw["x"][:, :3], d.data["coordinates"])
    assert torch.equal(raw["x"][:, 3:6], d.data["sizes"])
    assert torch.equal(raw["edge"], d.data["edge_references"]["edge"])
    dummy = tmp_path / "older.pt"
    save(dummy, dict(format_version="static-map-memory-h3-v1"))
    with pytest.raises(ValueError):
        load_memory(dummy)
    enc = open_encoder(out / "encoder_only.pt")
    assert not any(p.requires_grad for p in enc.model.parameters())
    joint = open_encoder(out / "encoder_only.pt", trainable=True)
    assert not joint.model.training
    for key, p in joint.model.named_parameters():
        assert p.requires_grad == (".attention.lin_skip." not in key)
        torch.testing.assert_close(p, enc.model.state_dict()[key])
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
    t = build_targets(g, i, s, DEFAULT["training"], 1)
    m, t, total, terms, counts, p = one(
        model, head, g, i, t, DEFAULT, torch.ones(len(s["labels"])), torch.device("cpu")
    )
    metrics = describe(predictions(head, m, t, p, g, s), len(s["labels"]))
    assert metrics["content"]["all"]["micro_f1"] is None
    assert terms["region_pair"] is None and not counts["region_presence"]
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
    assert verify(d, record)["regions"] == 0
    assert d.get_region_members([])["node_embeddings"].shape == (0, 512)
    assert d.get_region_passages([])["rows"] == []
    import subprocess, sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from cognitive_vln.static_map.memory import load_memory
d=load_memory(sys.argv[1])
assert not d.get_region_directory([])['rows']
assert 'cognitive_vln.static_map.model' not in sys.modules
assert 'cognitive_vln.static_map.text' not in sys.modules
""",
            str(path),
        ],
        check=True,
    )


def test_contents_before_topology_and_paths():
    data = example_scene(False)
    data["semantic"]["relations"]["link"] = dict(
        subject="r",
        object="other",
        type="connected_passage",
        status="verified_geometry",
    )
    g, s, ids, model, h = setup(data)
    i = build_index(g)
    t = build_targets(g, i, s, DEFAULT["training"], 173)
    assert t["region_pairs"]["bucket"].tolist() == [0]
    assert t["region"]["counts"].flatten().tolist() == [5, 0]
    a = model(clean_view(g), i)
    data["semantic"]["relations"].clear()
    other, _, _ = fixture_graph(data)
    b = model(clean_view(other), build_index(other))
    torch.testing.assert_close(a.region_content, b.region_content)
    assert not torch.allclose(a.region_topology, b.region_topology)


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
        context_landmarks={},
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


def test_read_only_landmark_has_semantic_membership_without_any_action():
    data = example_scene()
    context = dict(name="sink", category="sink", position=[1, 1, 0], region="r")
    data["context_landmarks"]["washbasin"] = context
    raw = graph(data)
    index = build_index(raw)
    item = raw["ids"].index("washbasin")
    assert "sink" in raw["texts"][item]
    assert item in index["region_member_rows"]
    assert item not in index["object_approach_index"]
    assert item not in raw["decision_edges"]
    assert not raw["decision_flags"][item].any()
    context["anchor"] = "g0"
    with pytest.raises(ValueError, match="cannot define navigation actions"):
        graph(data)


def fixture_graph(data=None):
    torch.manual_seed(43)
    raw = graph(data or example_scene())
    schema = fit([raw])
    schema.update(
        object_labels=["chair"], object_to_label=[schema["labels"].index("chair")]
    )
    g = inputs(raw, schema, torch.randn(len(raw["ids"]), 8))
    return g, schema, raw["ids"]


def test_passage_reverse_exclusion_and_directed_membership():
    from cognitive_vln.static_map.candidates import Pools
    from cognitive_vln.static_map.data import RELATIONS
    from cognitive_vln.static_map.targets import random_links

    data = example_scene(False)
    sem = data["semantic"]
    for j, name in enumerate(("r", "other", "third", "fourth")):
        sem["regions"][name] = dict(position=[j, 0, 0], entities=[])
    for a, b in [
        ("r", "other"),
        ("other", "third"),
        ("third", "fourth"),
        ("third", "r"),
    ]:
        sem["relations"][a + b] = dict(
            subject=a, object=b, type="connected_passage", status="verified_geometry"
        )
    g, _, ids = fixture_graph(data)
    pool = Pools(g)
    a, b, c, d = map(ids.index, ("r", "other", "third", "fourth"))
    rel = RELATIONS.index("connected_passage")
    assert pool.known[b, rel] == {a, c}
    assert ids.index("s0") not in pool.known[a, RELATIONS.index("membership")]
    query = torch.tensor([pool.edges.index([b, c])])
    for batch in [
        random_links(pool, query, 1),
        pool.candidates(query, "hard_same_region", 1),
        pool.candidates(query, "hard_distance", 1),
    ]:
        assert batch["pairs"][1, ~batch["positive"]].tolist() == [d]


def test_training_draws_replay_and_reuse(monkeypatch):
    from cognitive_vln.static_map import targets
    from cognitive_vln.static_map.candidates import Pools

    data = example_scene()
    for j in range(6):
        data["semantic"]["regions"][str(j)] = dict(entities=[])
    g, s, _ = fixture_graph(data)
    settings = dict(DEFAULT["training"], pair_budget=16, region_pair_budget=3)
    fixed = build_targets(g, build_index(g), s, settings, 173)
    saved = copy.deepcopy(fixed)
    pool = Pools(g)
    monkeypatch.setattr(
        targets, "distances", lambda *_: pytest.fail("recomputed paths")
    )

    def draw(seed):
        return targets.sample_targets(g, fixed, settings, seed, pool)

    a, b = draw(174), draw(175)
    assert len(a["edges"].unique()) == 16
    assert set(g["rel"][a["edges"]].tolist()) == set(g["rel"].tolist())
    assert a["region_pairs"] is fixed["region_pairs"]
    for k in ("edges", "region_sample"):
        assert set(a[k].tolist()) != set(b[k].tolist())
    for k in ("random", "instance_pairs"):
        assert not torch.equal(a[k]["pairs"], b[k]["pairs"])
    torch.testing.assert_close(a, draw(174))
    torch.testing.assert_close(saved, fixed)


def test_inventory_empty_unknown_and_unlabeled():
    data = example_scene(False)
    sem = data["semantic"]
    sem["regions"]["other"]["entities"] = []
    sem["regions"]["unknown"] = dict(entities=None)
    sem["region_groups"]["parent"] = dict(entities=["s0"])
    sem["entities"]["s1"]["category"] = None
    g, s, _ = fixture_graph(data)
    t = build_targets(g, build_index(g), s, DEFAULT["training"], 173)["region"]
    assert t["known_empty"].tolist() == [False, True, False, False]
    assert t["count_valid"].flatten().tolist() == [False, True, False, False]
    assert t["presence_valid"].flatten().tolist() == [True, True, False, False]
    assert t["counts"][1].sum() == 0


def test_physical_metrics_and_sampling_support():
    from cognitive_vln.static_map.evaluation import (
        predictions,
        describe,
        content_metrics,
    )

    g, s, _, enc, head = setup()
    g["eval_label"] = g["label"]
    idx = build_index(g)
    t = build_targets(g, idx, s, dict(DEFAULT["training"], pair_budget=12), 173)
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
    valid = torch.tensor([[True, True, False]])
    zero = content_metrics(
        torch.tensor([[1.0, -1.0, 1.0]]),
        torch.tensor([[0.0, 1.0, 1.0]]),
        torch.zeros(1, 3),
        valid,
        valid,
    )
    assert zero["nonzero_mae"] is None
    assert zero["zero_count_fp_rate"] == zero["zero_presence_fp_rate"] == 0.5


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


def matched_rooms():
    data = example_scene()
    sem = data["semantic"]
    sem["entities"].clear()
    sem["portals"]["p"]["position"] = [2, 0, 0]
    for j, r in enumerate(("r", "other")):
        sem["regions"][r].update(position=[0, 0, 0], area_m2=10 + 10 * j)
        for k, cls in enumerate(("chair", "table", "window")):
            idx = k ^ j if k < 2 else k
            sem["entities"][r + cls] = dict(
                category=cls,
                region=r,
                anchor=None,
                targets=[],
                position=[[0, 0, 0], [4, 0, 0], [0, 0, 1]][idx],
                attributes=dict(
                    color=["red", "blue", "unknown"][idx],
                    material=["wood", "metal", None][idx],
                ),
            )
    raw = graph(data)
    s = fit([raw])
    s["object_labels"] = ["chair", "table", "window"]
    s["object_to_label"] = [s["labels"].index(name) for name in s["object_labels"]]
    g = inputs(raw, s, torch.zeros(len(raw["ids"]), 8))
    g["eval_label"] = g["label"]
    return g, s, raw["ids"]


def test_fact_questions_bind_attributes_and_coordinates():
    from cognitive_vln.static_map.facts import FAMILIES

    g, s, ids = matched_rooms()

    def query():
        t = build_targets(g, build_index(g), s, DEFAULT["training"], 173)
        torch.testing.assert_close(*t["region"]["counts"])
        f = t["facts"]
        return {
            (r, FAMILIES[k], a, b): v
            for (r, k, a, b), v in zip(f["questions"].tolist(), f["answers"].tolist())
        }

    answers = query()
    for task, value in [("color", "red"), ("material", "wood")]:
        arg = next(i + 2 for i, v in enumerate(s["attrs"]) if v.endswith(":" + value))
        assert answers[0, task, 0, arg] and not answers[1, task, 0, arg]
        assert answers[1, task, 1, arg] and not answers[0, task, 1, arg]
        assert (0, task, 2, arg) not in answers
    assert answers[0, "near", 0, 2] and not answers[1, "near", 0, 2]
    assert answers[0, "object_cell", 0, 4] and answers[1, "object_cell", 0, 5]
    assert answers[0, "portal_cell", 3, 5]
    g["valid"][ids.index("otherchair"), 0] = False
    excluded = query()
    assert (1, "near", 0, 2) not in excluded and (
        1,
        "object_cell",
        0,
        4,
    ) not in excluded


def test_fact_gradient_and_matched_report():
    from cognitive_vln.static_map.evaluation import (
        predictions,
        describe,
        merge_predictions,
    )
    from cognitive_vln.static_map.objectives import loss
    from cognitive_vln.static_map.facts import report

    g, s, _ = matched_rooms()
    cfg = dict(DEFAULT["architecture"], hidden_dim=32, memory_dim=16)
    enc = IndexedMapEncoder(s, 8, cfg).eval()
    head = DiagnosticHeads(s, 8, cfg)
    idx = build_index(g)
    t = build_targets(g, idx, s, DEFAULT["training"], 173)
    m = enc(clean_view(g), idx)
    _, terms, counts, p = loss(
        head, m, t, DEFAULT["loss_weights"], torch.ones(len(s["labels"]))
    )
    assert counts["region_facts"] > 0
    terms["region_facts"].backward()
    assert any(
        v.grad is not None and v.grad.norm() > 0
        for v in enc.content_output.parameters()
    )
    assert all(
        v.grad is None
        for mod in [enc.local_output, enc.topology_output]
        for v in mod.parameters()
    )
    x = predictions(head, m, t, p, g, s)
    changed = replace(
        m,
        node_embeddings=torch.randn_like(m.node_embeddings),
        region_topology=torch.randn_like(m.region_topology),
    )
    x2 = predictions(head, changed, t, p, g, s)
    torch.testing.assert_close(x["fact_score"], x2["fact_score"])
    metrics = describe(x, len(s["labels"]))
    assert metrics["region_fields"]["area_m2"]["n"] == 2
    assert metrics["region_fields"]["area_m2"]["matched_pairs"] == 1
    assert metrics["region_facts"]["near"]["matched_pairs"] == 2
    assert metrics["region_facts"]["shape"]["accuracy"] is None
    perfect = dict(x, fact_score=x["fact_answer"].float())
    assert (
        report(merge_predictions([perfect, perfect]))["color"][
            "matched_strict_accuracy"
        ]
        == 1
    )
    assert (
        report(dict(x, fact_score=torch.zeros_like(x["fact_score"])))["near"][
            "matched_strict_accuracy"
        ]
        == 0
    )


def test_decision_graph_preserves_directions_and_conditions_contents():
    g, _, ids, model, _ = setup()
    assert g["decision_flags"][ids.index("g0")].tolist() == [True, False]
    assert g["decision_flags"][ids.index("g2")].tolist() == [False, True]
    assert g["decision_edges"].tolist() == [[ids.index("g0")], [ids.index("g2")]]
    view, index = clean_view(g), build_index(g)
    result = model(view, index)
    other = model(replace(view, decision_flags=view.decision_flags.flip(1)), index)
    assert not torch.equal(result.region_content, other.region_content)
    result.region_content[:, 0].sum().backward()
    assert model.decision_encoder.role.weight.grad.norm() > 0
    assert model.decision_encoder.edge.weight.grad.norm() > 0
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


def test_prototypes_use_only_train_and_all_direct_members_count():
    g, schema, ids, model, head = setup()
    # Five identical objects in one room. The second room has none.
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
    unknown = dict(
        g, label=torch.full_like(g["label"], -1), inventory_known=~g["inventory_known"]
    )
    second = model(clean_view(unknown), index)
    assert torch.equal(first.region_content, second.region_content)
    result = first.region_content
    count = head.contents(result)[1].flatten().expm1()
    torch.testing.assert_close(
        count, torch.tensor([5.0, 0.0]) * (-branch.unknown).sigmoid()
    )
    assert (head.contents(result)[0] > 0).flatten().tolist() == [True, False]
    assert torch.isfinite(result).all()
    # Unseen text has no support. This does not change memberships or labels.
    unsupported = model(replace(view, text=-view.text), index)
    torch.testing.assert_close(
        head.contents(unsupported.region_content)[1], torch.zeros_like(result[:, :1])
    )


def test_spatial_pool_keeps_far_members_and_ignores_member_order():
    from cognitive_vln.static_map.spatial import write_positions

    g, schema, ids, model, head = setup(memory_dim=512)
    g["text"][[ids.index(f"s{j}") for j in range(5)]] = 1.0
    model.inventory.fit(
        SimpleNamespace(split="train", graphs={"tiny": g}, schema=schema)
    )
    view = clean_view(g)
    # Exercise the pooling operation with 21 members of a single class.
    rows = torch.arange(21)
    origin = 21
    view = replace(
        view,
        kind=view.kind[ids.index("s0")].expand(22),
        text=view.text[ids.index("s0")].expand(22, -1),
        numeric_valid=torch.ones(22, 3, dtype=torch.bool),
        coordinates=torch.zeros(22, 3),
    )
    view.coordinates[:21, 0] = torch.arange(21)
    index = dict(
        region_rows=torch.tensor([origin]),
        region_member_source=torch.full_like(rows, DIRECT),
        region_member_rows=rows,
        region_member_ptr=torch.tensor([0, 21]),
    )
    hidden = torch.zeros(22, 32)

    def encode():
        _, classes, spatial = model.inventory(view, index, hidden)
        return write_positions(3 * classes, model.content_mix, *spatial, model.ridge)

    original = encode()
    index["region_member_rows"] = rows.flip(0)
    torch.testing.assert_close(encode(), original)
    view.coordinates[20, 1] = 3
    new = encode()
    assert not torch.allclose(new, original)
    _, predicted = head.contents(new)
    count = predicted.expm1().round().long()
    assert count.item() == 21
    query = torch.tensor([0])
    result, valid = head.fact_head.locations(new, query, query, count)
    assert valid.all()
    torch.testing.assert_close(result[0], view.coordinates[:21], atol=0.05, rtol=0.05)
    new[:, 0].sum().backward()
    assert model.inventory.position.weight.grad.norm() > 0
    assert model.inventory.spatial_keys.weight.grad.norm() > 0


def test_regression_keeps_separate_rooms_and_missing_geometry():
    from cognitive_vln.static_map.spatial import write_positions

    layer = torch.nn.Linear(32, 32, bias=False)
    base = torch.randn(4, 32)
    keys = torch.randn(5, 4, 32)
    values = torch.randn(5, 4)
    room = torch.tensor([0, 2, 0, 2, 2])
    result = write_positions(base, layer, room, keys, values, 0.003)
    for index in range(len(base)):
        take = room == index
        subset = write_positions(
            base[index : index + 1],
            layer,
            room[take] * 0,
            keys[take],
            values[take],
            0.003,
        )
        torch.testing.assert_close(subset[0], result[index])
    torch.testing.assert_close(result[[1, 3]], base[[1, 3]])
    result.square().sum().backward()
    assert torch.isfinite(layer.weight.grad).all()


def test_passages_exclude_parents_and_ambiguous_portals():
    from cognitive_vln.static_map.passage import connectivity, walks, PassageEncoder

    index = dict(
        region_rows=torch.tensor([1, 3, 4, 6, 8]),
        base_region_mask=torch.tensor([True, True, True, True, False]),
        node_region_ptr=torch.zeros(10, dtype=torch.long),
        region_passage_index=torch.tensor(
            [
                [0, 3, 0],
                [1, 1, 0],
                [1, 0, 1],
                [2, 0, 2],
                [0, 2, 3],
                [2, 2, 4],
                [3, 2, 5],
                [3, 8, 6],
            ]
        ).T,
    )
    adj = connectivity(index)
    assert adj.nonzero().tolist() == [[0, 1], [1, 0], [1, 2], [2, 1]]
    prob, _ = walks(adj, 3)
    torch.testing.assert_close(prob[0, 2], torch.tensor([0.0, 0.5, 0.0]))
    block = PassageEncoder(16, DEFAULT["architecture"]["region_topology"], 0).eval()
    x = torch.randn(5, 16)
    out = block(x, index)
    assert torch.equal(out[3:], x[3:])
    changed = x.clone()
    changed[3:] += 50
    torch.testing.assert_close(block(changed, index)[:3], out[:3])
    out[0, 1].backward()
    assert block.layers[-1].edge_out.weight.grad.norm() > 0


def test_branch_loss_counts_shortest_ties_and_skips_uninformative_choices():
    import math
    from cognitive_vln.static_map.passage import branch_loss

    pairs = dict(
        pairs=torch.tensor([[0, 0, 0, 0, 1, 2], [1, 2, 3, 4, 4, 4]]),
        bucket=torch.tensor([0, 0, 0, 1, 0, 0]),
    )
    z = torch.eye(5, requires_grad=True)
    loss, n = branch_loss(z, pairs)
    assert n == 1
    assert loss.item() == pytest.approx(math.log(3 / 2))
    loss.backward()
    assert torch.isfinite(z.grad).all()
    assert z.grad[4, 1] == z.grad[4, 2] < 0 < z.grad[4, 3]
    empty = {k: v[..., :0] for k, v in pairs.items()}
    loss, n = branch_loss(z, empty)
    assert loss == 0 and n == 0
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_extend_preserves_optimizer_and_parent_selection(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    cfg = copy.deepcopy(DEFAULT)
    tiny_graph_layers(cfg, monkeypatch)
    cfg["training"]["epochs"] = 2
    parent = tmp_path / "original"
    out = tmp_path / "extension"
    run(tmp_path, parent, cfg, "cpu", train_only=True)
    old = load(parent / "last.pt")
    with pytest.raises(ValueError, match="more epochs"):
        run(tmp_path, out, cfg, "cpu", train_only=True, extend_from=parent)
    extra = copy.deepcopy(cfg)
    extra["training"]["epochs"] = 4
    for key in ("learning_rate", "transfer_lr", "pair_lr", "spatial_lr"):
        extra["training"][key] *= 0.25
    invalid = copy.deepcopy(extra)
    invalid["training"]["seed"] += 1
    with pytest.raises(ValueError, match="schedule"):
        run(tmp_path, out, invalid, "cpu", train_only=True, extend_from=parent)
    run(tmp_path, out, extra, "cpu", train_only=True, extend_from=parent)
    current = load(out / "last.pt")
    assert current["epoch"] == 4 and current["history"][:2] == old["history"]
    assert current["history"][2]["training"]["lr"][0] > 0
    assert current["history"][-1]["training"]["lr"][-1] == 0
    assert best(current["history"]) == load(out / "best_preservation.pt")["epoch"]
    assert read(out / "data_contract.json")["extension"]["run_id"] == old["run_id"]
    assert load(parent / "last.pt")["epoch"] == 2
    for key, value in old["optimizer"]["state"].items():
        assert current["optimizer"]["state"][key]["step"] == 2 * value["step"]
    run(tmp_path, out, extra, "cpu", export_only=True, extend_from=parent)
