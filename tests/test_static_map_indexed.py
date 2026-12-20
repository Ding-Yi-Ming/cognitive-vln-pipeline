"""IndexedMemory v1 uses generated maps and dummy frozen text features for CI only."""

from dataclasses import replace
import copy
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
from cognitive_vln.static_map.views import clean_view
from cognitive_vln.static_map.training import run
from cognitive_vln.static_map.targets import build_targets
from cognitive_vln.static_map.selection import best
from cognitive_vln.static_map.common import save, load, read, dump
from cognitive_vln.static_map.scoring import ranking


def setup(data=None):
    g, s, ids = fixture_graph(data)
    cfg = dict(DEFAULT["architecture"], hidden_dim=32, memory_dim=16)
    return g, s, ids, IndexedMapEncoder(s, 8, cfg).eval(), DiagnosticHeads(s, 8, cfg)


def test_contract():
    assert read_config("configs/static_map_indexed.json") == DEFAULT
    with pytest.raises(ValueError):
        validate(dict(DEFAULT, training=dict(DEFAULT["training"], masked_weight=0.5)))
    assert best([dict(epoch=i, validation=dict(clean_loss=1.0)) for i in (2, 1)]) == 1
    with pytest.raises(ValueError):
        best([dict(epoch=1, validation=dict(clean_loss=float("nan")))])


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
    for key in ("kind", "categorical", "text", "x", "valid", "centroid", "base_region"):
        changed[key] = g[key][perm]
    changed["edge"] = perm.argsort()[g["edge"][:, edge_perm]]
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


def test_single_run(tmp_path, monkeypatch):
    raw = prepared(tmp_path, monkeypatch)
    cfg = copy.deepcopy(DEFAULT)
    cfg["training"].update(epochs=2, precision="fp32")
    cfg["architecture"].update(hidden_dim=32, memory_dim=16)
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
    run(tmp_path, out, cfg, "cpu", True)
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
    cfg["architecture"].update(hidden_dim=16, memory_dim=16)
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
    g, s, ids, model, head = setup(data)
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
            memory_dim=16,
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
    assert d.get_region_members([])["node_embeddings"].shape == (0, 16)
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
        settings=dict(geometry_mode="official_navmesh"),
        source=dict(object_label_source="official_mp3d"),
        semantic=sem,
        geometry=dict(nodes=nodes, edges=edges),
        decision_graph={"nodes": ["g0"]},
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
