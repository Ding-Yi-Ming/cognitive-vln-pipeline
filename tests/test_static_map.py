"""CPU checks for the isolated static-map experiment."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from cognitive_vln.static_map.data import FIELDS, fit, graph, unique
from cognitive_vln.static_map.training import learning_rate, read_config
from cognitive_vln.static_map.dataset import check_graph, check_splits
from cognitive_vln.static_map.evaluation import Accumulator, classification, selection_score
from cognitive_vln.static_map.objectives import balanced, losses, sample_links, sample_edges
from cognitive_vln.static_map.model import ABLATIONS, Tasks, clean_mask, inputs, masks, messages
from cognitive_vln.static_map.text import pool


def example():
    nodes = {f"g{i}": dict(position=[float(i), 0, 0], floor=0, regions=["r"])
             for i in range(6)}
    edges = {f"{a}:{b}": {"from": f"g{a}", "to": f"g{b}", "length_m": 1,
                         "status": "geometry_verified"}
             for i in range(5) for a, b in [(i, i+1), (i+1, i)]}
    entities = {f"s{i}": dict(name="chair", category="chair", position=[i, 1, 1],
                             region="r", anchor=f"g{i}", aliases=["seat"],
                             landmark_extent=dict(size_xyz_m=[1, 2, 3]),
                             targets=[dict(node=f"g{i}", kind="near_landmark")])
                for i in range(5)}
    sem = dict(entities=entities, portals={}, relations={}, region_groups={},
               regions={"r": dict(category="room", nodes=list(nodes))})
    return dict(schema_version=7, settings=dict(geometry_mode="official_navmesh"),
                source=dict(object_label_source="official_mp3d"), semantic=sem,
                geometry=dict(nodes=nodes, edges=edges), decision_graph={"nodes": ["g0"]})


def batch():
    g = graph(example())
    schema = fit([g])
    return inputs(g, schema, torch.nn.functional.normalize(torch.randn(len(g["ids"]), 8), dim=1)), schema


def test_all_rows_and_masks():
    g = graph(example())
    assert len(g["ids"]) == 17 == len(set(g["ids"]))
    assert g["ids"][:6] == [f"g{i}" for i in range(6)]
    assert g["ids"][-1] == "approach:s4:0"
    assert g["x"][-1, :3].tolist() == [4., 0., 0.]
    assert g["valid"][:, 3].sum() == 5
    assert g["x"].size(1) == len(FIELDS)
    assert "seat" in g["texts"][6] and "s0" not in g["texts"][6]
    assert "g0" not in g["texts"][0]
    assert torch.isfinite(g["e"]).all()
    with pytest.raises(ValueError):
        unique([("id", 1), ("id", 2)])
    data = example()
    data["geometry"]["nodes"]["g0"]["position"][2] = float("nan")
    with pytest.raises(ValueError):
        graph(data)
    data = example()
    data["geometry"]["edges"]["0:1"]["to"] = "gone"
    with pytest.raises(ValueError):
        graph(data)


def test_pair_removal_and_paired_folds():
    g, _ = batch()
    folds = [masks(g, 173, i) for i in range(5)]
    assert (sum(m["sem"].int() for m in folds) == 1).all()
    assert (sum(m["fields"][:, :6].int() for m in folds) == 1).all()
    for m in folds:
        a, b = g["edge"][:, m["held"]]
        hidden = set(zip(a.tolist(), b.tolist())) | set(zip(b.tolist(), a.tolist()))
        for kw in ({}, {"rewire": 123}, {"shuffle": 456}):
            edge, rel, features = messages(g, m["held"], m["fields"][:, 0], **kw)
            assert not hidden.intersection(zip(*edge.tolist()))
            assert len(rel) == len(features) == edge.size(1)
        assert torch.equal(m["held"], masks(g, 173, m["seed"] - 173)["held"])


def test_pooling_and_metrics():
    v = torch.tensor([[[9., 2.], [1., 0.], [0., 1.], [8., 7.], [5., 9.]]])
    y = pool(v, torch.tensor([[1, 1, 1, 1, 0]]), torch.tensor([[1, 0, 0, 1, 0]]))
    torch.testing.assert_close(y, torch.full((1, 2), 2 ** -.5))
    with pytest.raises(ValueError):
        pool(v, torch.zeros(1, 5), torch.zeros(1, 5))
    # The third class is unseen by the decoder and must count as an error.
    metric = classification(torch.tensor([[1., 0, 0], [0., 1, 0], [1., 0, 0]]))
    assert metric["accuracy"] == pytest.approx(2/3)
    assert metric["macro_f1"] == pytest.approx((2/3+1)/3)
    assert metric["per_class"]["2"] == {"n": 1, "f1": 0.}
    empty = Accumulator(["chair"]).result()
    assert empty["coords_mae_m"] is None and empty["numeric"]["x"]["n"] == 0
    with pytest.raises(ValueError):
        selection_score({"pooled": empty}, {"pooled": empty})
    clean = dict(pooled=dict(object_category=dict(macro_f1=.7), coords_mae_m=1.))
    masked = dict(pooled=dict(recorded_links=dict(mrr=.8)))
    assert selection_score(clean, masked) == pytest.approx(.5*.7+.25/2+.25*.8)
    cfg = read_config("configs/static_map.json")
    assert 0 < learning_rate(1, 100, cfg) < learning_rate(5, 100, cfg)
    assert learning_rate(100, 100, cfg) == 0


def test_balanced_fields_and_empty_targets():
    kind = torch.tensor([0, 0, 0, 1])
    values = torch.tensor([[1., 0], [3, 8], [5, 0], [9, 0]], requires_grad=True)
    ok = values.detach() != 0
    assert balanced(values, ok, kind).item() == pytest.approx(((3 + 8)/2 + 9)/2)
    empty = balanced(values, ~torch.ones_like(ok), kind)
    assert empty.item() == 0
    empty.backward()
    assert torch.all(values.grad == 0)


def test_recorded_link_candidates():
    g = dict(kind=torch.tensor([0]*7 + [1, 1]), edge=torch.tensor([[0, 0, 0], [1, 2, 7]]),
             rel=torch.tensor([1, 1, 1]))
    ids = sample_edges(g, torch.tensor([True, True, False]), 1, 9)
    assert len(ids) == 1 and int(ids[0]) in (0, 1)
    links = sample_links(g, torch.arange(3), 4, 173)
    assert (links["attempted"], links["groups"], links["width"]) == (3, 2, 5)
    assert links["relation"].tolist() == [1]*10
    for i, targets in enumerate(links["pairs"][1].reshape(2, 5).tolist()):
        assert targets[0] == i + 1
        assert set(targets[1:]) == {3, 4, 5, 6}
    assert sample_links(g, torch.tensor([2]), 4, 173)["pairs"].shape == (2, 0)


def test_splits_and_graph_contract():
    splits = {"train": list(range(61)), "val_unseen": list(range(61, 72)), "test": list(range(72, 90))}
    audit = dict(splits=splits, fit_split="train", maps=dict.fromkeys(range(90)))
    check_splits(audit)
    splits["test"][0] = 0
    with pytest.raises(ValueError):
        check_splits(audit)
    g = graph(example())
    info = dict(nodes=len(g["ids"]), edges=len(g["rel"]))
    check_graph(g, info)
    g["group"][0] += 1
    with pytest.raises(ValueError, match="masking groups"):
        check_graph(g, info)


def test_singleton_semantics_and_geometric_leakage():
    g, _ = batch()
    singleton = g["kind"] == 2
    assert singleton.sum() == 1
    hits = sum(int(masks(g, i)["sem"][singleton]) for i in range(100))
    assert 5 < hits < 40
    for fold in range(5):
        m = masks(g, 173, fold)
        fields = m["fields"]
        assert torch.equal(fields[:, 6:12].all(1), fields[:, 0] | fields[:, 3])
        edge, _, f = messages(g, m["held"], fields[:, 0])
        hidden = fields[edge[0], 0] | fields[edge[1], 0]
        assert (f[hidden, :7] == 0).all() and (f[hidden, 10:17] == 0).all()


def test_encoder_and_pretext_tasks():
    g, schema = batch()
    m = masks(g, 23)
    torch.manual_seed(19)
    task = Tasks(schema, 8)
    torch.manual_seed(19)
    other = Tasks(schema, 4)
    for (k, p), (key, q) in zip(task.named_parameters(), other.named_parameters()):
        assert k == key and p.data_ptr() != q.data_ptr()
        if not k.startswith(("encoder.projection.0.", "semantic_output.")):
            assert torch.equal(p, q)
    del other
    weights = read_config("configs/static_map.json")["loss_weights"]
    for clean in (True, False):
        mask = clean_mask(g) if clean else m
        ids = torch.arange(len(g["rel"])) if clean else mask["held"].nonzero().flatten()
        z = task.encoder(g, mask)
        assert z.shape == (17, 256)
        pred = task.predict(z, g["edge"][:, ids])
        links = sample_links(g, ids, 4, 173)
        loss, terms = losses(task, z, pred, g, mask, ids, weights,
                             torch.ones(len(schema["labels"])), clean, links)
        assert set(terms) == set(weights) and torch.isfinite(loss)
        if not clean:
            assert terms["kind"] == terms["attributes"] == 0
        (loss * (1 if clean else .5)).backward()
    assert task.encoder.projection[0].weight.grad.norm() > 0
    assert task.encoder.pool.queries.grad.norm() > 0
    assert task.contents.weight.grad.norm() > 0
    assert task.semantic_output.weight.grad.norm() > 0
    assert task.link[-1].weight.grad.norm() > 0
    task.eval()
    with torch.inference_mode():
        for mode in ABLATIONS:
            output = task.encoder(g, m, mode)
            assert output.shape == z.shape and torch.isfinite(output).all()
        absent = {**g, "text": torch.randn_like(g["text"])}
        torch.testing.assert_close(task.encoder(g, m, "no_text"), task.encoder(absent, m, "no_text"))
        changed = {**g, "text": g["text"].masked_fill(m["sem"][:, None], 42)}
        torch.testing.assert_close(task.encoder(g, m), task.encoder(changed, m))


def test_pair_training_resume_and_export(tmp_path, monkeypatch):
    """Use tiny synthetic buildings to exercise held-out evaluation without the real test set."""
    from cognitive_vln.static_map import inference, model, training
    from cognitive_vln.static_map.common import dump, load, read, save
    from cognitive_vln.static_map.compare import compare, select_pair
    from cognitive_vln.static_map.data import SPLITS, describe
    from cognitive_vln.static_map.text import CHECKPOINTS, DESCRIPTIONS

    for module in (model, inference, training):
        monkeypatch.setattr(module, "D", 16)
    raw = graph(example())
    maps, splits, rows = {}, {}, {}
    (tmp_path / "graphs").mkdir()
    for split, (folder, _) in list(SPLITS.items()):
        monkeypatch.setitem(SPLITS, split, (folder, 1))
        scene = f"map_{split}"
        splits[split] = [scene]
        maps[scene] = describe(raw)
        rows[scene] = dict(ids=raw["ids"], text_index=torch.arange(len(raw["ids"])))
        save(tmp_path / "graphs" / f"{scene}.pt", dict(**raw, source=dict(scene=scene, split=split)))
    dump(tmp_path / "audit.json", dict(splits=splits, maps=maps, fit_split="train"))
    dump(tmp_path / "schema.json", fit([raw]))
    dump(tmp_path / "descriptions.json", DESCRIPTIONS)
    save(tmp_path / "text_index.pt", dict(texts=raw["texts"], rows=rows))
    settings = read_config("configs/static_map.json")
    settings.update(epochs=1, link_negatives=2, val_mask_folds=5)
    config = tmp_path / "cfg.json"
    dump(config, settings)
    out, device = tmp_path / "out", torch.device("cpu")
    for i, (name, (repo, revision)) in enumerate(CHECKPOINTS.items()):
        dim = 4 + i
        meta = dict(checkpoint=repo, revision=revision, dimension=dim, frozen=True,
                    pooling="attention mask mean excluding special tokens", normalization="L2")
        save(tmp_path / f"{name}.pt", dict(metadata=meta, gallery=torch.randn(len(DESCRIPTIONS), dim),
                                          vectors=torch.randn(len(raw["ids"]), dim)))
        training.train(tmp_path, out, name, config, 173, device)
        training.train(tmp_path, out, name, config, 173, device, resume=True)
        dump(config, dict(settings, epochs=2))
        with pytest.raises(ValueError, match="differs"):
            training.train(tmp_path, out, name, config, 173, device, resume=True)
        dump(config, settings)
    select_pair(out, 173)
    for name in CHECKPOINTS:
        path = out / "seed_173" / name
        result = path / "evaluation_test.json"
        training.evaluate_checkpoint(tmp_path, path / "best.pt", result, device)
        report = read(result)
        assert report["clean"]["pooled"]["object_category"]["n"] == 5
        assert report["masked"]["pooled"]["object_category"]["n"] == 5
        assert report["masked"]["pooled"]["kind_accuracy"] is None
        assert report["clean"]["pooled"]["region_contents"]["n"] == 1
        assert report["masked"]["pooled"]["region_contents"]["micro_f1"] is None
        dest = path / "export"
        training.export(tmp_path, path / "best.pt", dest, device)
        api = inference.StaticMapEncoder(dest / "encoder_only.pt", "cpu")
        assert not any(k.startswith("encoder.") for k in load(dest / "decoder_only.pt")["state"])
        cache = load(tmp_path / f"{name}.pt")
        encoded = api.encode_graph(raw, cache["vectors"], cache["metadata"])
        exported = load(dest / "map_test.pt")
        assert encoded["node_ids"] == exported["node_ids"] == raw["ids"]
        for key in ("embeddings", "region_tokens", "region_node_index"):
            torch.testing.assert_close(encoded[key], exported[key])
        assert encoded["region_tokens"].shape == (2, 16)
        assert [raw["ids"][i] for i in encoded["region_node_index"]] == ["r", "r"]
        with pytest.raises(ValueError, match="revision"):
            api.encode_graph(raw, cache["vectors"], dict(cache["metadata"], revision="changed"))
    compare(out, out / "comparison.md", 173)
    assert "edgecoder" in (out / "comparison.md").read_text()


def test_region_topology_and_held_portal():
    from cognitive_vln.static_map.data import RELATIONS
    data = example()
    sem = data["semantic"]
    sem["regions"]["other"] = dict(category="room", nodes=[])
    sem["portals"]["p"] = dict(connections=["r", "other"], anchors=[])
    raw = graph(data)
    schema = fit([raw])
    g = inputs(raw, schema, torch.randn(len(raw["ids"]), 8))
    task = Tasks(schema, 8).eval()
    r, other, obj = (raw["ids"].index(k) for k in ("r", "other", "s0"))
    modified = dict(g, text=g["text"].clone())
    modified["text"][obj] += torch.arange(8)
    with torch.no_grad():
        z, slots, owner = task.encoder(g, return_memory=True)
        assert owner.tolist() == [r, r, other]
        torch.testing.assert_close(z[r], slots[:2].mean(0))
        assert not torch.allclose(z[other], task.encoder(modified)[other])
        m = clean_mask(g)
        m["held"] = (g["rel"] == RELATIONS.index("portal_region")) & (g["edge"][1] == other)
        torch.testing.assert_close(task.encoder(g, m)[other], task.encoder(modified, m)[other])
        m["held"].fill_(True)
        _, slots, owner = task.encoder(g, m, return_memory=True)
        assert owner.tolist() == [r, other] and torch.isfinite(slots).all()


def test_roomless_and_slot_budget():
    from cognitive_vln.static_map.model import RegionPool, D, EDGE_DIM
    data = example()
    data["semantic"]["regions"].clear()
    for row in data["geometry"]["nodes"].values():
        row["regions"] = []
    for row in data["semantic"]["entities"].values():
        row["region"] = None
    raw = graph(data)
    schema = fit([raw])
    g = inputs(raw, schema, torch.randn(len(raw["ids"]), 8))
    z, slots, owner = Tasks(schema, 8).encoder(g, return_memory=True)
    assert slots.shape == (0, D) and not len(owner) and torch.isfinite(z).all()
    src = torch.arange(40)
    edges = torch.stack((src, torch.full_like(src, 40)))
    _, slots, owner = RegionPool()(torch.randn(41, D), torch.tensor([40]), edges,
                                   torch.randn(40, EDGE_DIM))
    assert slots.shape == (4, D) and owner.tolist() == [40]*4

def test_sparse_mask_blocks_room_boundary_and_uses_recorded_passage():
    from cognitive_vln.static_map.model import routes
    from cognitive_vln.static_map.data import KINDS, RELATIONS
    kinds = torch.tensor([KINDS.index(k) for k in ("geometry", "geometry", "region", "region")])
    edge = torch.tensor([[0, 1, 0, 2], [2, 3, 1, 3]])
    rel = torch.tensor([RELATIONS.index(k) for k in
                        ("membership", "membership", "geometry", "connected_passage")])
    local, up, topology, down = routes(kinds, edge, rel)
    assert not local.any() and not down.any()
    assert up.tolist() == [True, True, False, False]
    assert topology.tolist() == [False, False, False, True]
