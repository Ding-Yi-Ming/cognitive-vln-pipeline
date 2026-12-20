"""CPU checks for the isolated static-map experiment."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from cognitive_vln.static_map.config import STRICT
from cognitive_vln.static_map.data import FIELDS, RELATIONS, fit, graph, unique
from cognitive_vln.static_map.dataset import check_graph, check_splits
from cognitive_vln.static_map.evaluation import classify
from cognitive_vln.static_map.model import Tasks, region_features
from cognitive_vln.static_map.objectives import (
    balanced,
    losses,
    sample_edges,
    sample_links,
)
from cognitive_vln.static_map.scoring import ranking
from cognitive_vln.static_map.targets import balanced_pairs, build_targets
from cognitive_vln.static_map.text import pool
from cognitive_vln.static_map.training import learning_rate, read_config
from cognitive_vln.static_map.views import (
    ABLATIONS,
    clean_mask,
    hierarchy,
    inputs,
    masks,
    messages,
    visible,
)


def example():
    nodes = {f"g{i}": dict(position=[float(i), 0, 0], floor=0, regions=["r"]) for i in range(6)}
    edges = {
        f"{a}:{b}": {"from": f"g{a}", "to": f"g{b}", "length_m": 1, "status": "geometry_verified"}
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


def batch():
    g = graph(example())
    schema = fit([g])
    return inputs(g, schema, torch.nn.functional.normalize(torch.randn(len(g["ids"]), 8), dim=1)), schema


def test_all_rows_and_masks():
    g = graph(example())
    assert len(g["ids"]) == 17 == len(set(g["ids"]))
    assert g["ids"][:6] == [f"g{i}" for i in range(6)]
    assert g["ids"][-1] == "approach:s4:0"
    assert g["x"][-1, :3].tolist() == [4.0, 0.0, 0.0]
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
    v = torch.tensor([[[9.0, 2.0], [1.0, 0.0], [0.0, 1.0], [8.0, 7.0], [5.0, 9.0]]])
    y = pool(v, torch.tensor([[1, 1, 1, 1, 0]]), torch.tensor([[1, 0, 0, 1, 0]]))
    torch.testing.assert_close(y, torch.full((1, 2), 2**-0.5))
    with pytest.raises(ValueError):
        pool(v, torch.zeros(1, 5), torch.zeros(1, 5))
    # The third class is unseen by the decoder and must count as an error.
    metric = classify(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 0]), 3)
    assert metric['accuracy'] == pytest.approx(2 / 3)
    assert metric['macro_f1'] == pytest.approx((2 / 3 + 1) / 3)
    assert metric['per_class']['2']['f1'] == 0
    assert (
        classify(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), 1)['accuracy']
        is None
    )
    cfg = read_config("configs/static_map.json")['training']
    assert 0 < learning_rate(1, 100, cfg) < learning_rate(5, 100, cfg)
    assert learning_rate(100, 100, cfg) == 0


def test_balanced_fields_and_empty_targets():
    kind = torch.tensor([0, 0, 0, 1])
    values = torch.tensor([[1.0, 0], [3, 8], [5, 0], [9, 0]], requires_grad=True)
    ok = values.detach() != 0
    assert balanced(values, ok, kind).item() == pytest.approx(((3 + 8) / 2 + 9) / 2)
    empty = balanced(values, ~torch.ones_like(ok), kind)
    assert empty.item() == 0
    empty.backward()
    assert torch.all(values.grad == 0)


def test_recorded_link_candidates():
    g = dict(
        kind=torch.tensor([0] * 7 + [1, 1]),
        edge=torch.tensor([[0, 0, 0], [1, 2, 7]]),
        rel=torch.tensor([1, 1, 1]),
    )
    ids = sample_edges(g, torch.tensor([True, True, False]), 1, 9)
    assert len(ids) == 1 and int(ids[0]) in (0, 1)
    links = sample_links(g, torch.arange(3), 4, 173)
    assert (links["attempted"], links["groups"], links["width"]) == (3, 2, 5)
    assert links["relation"].tolist() == [1] * 10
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


def example_scene(portal=True):
    data = example()
    data['semantic']['regions']['other'] = dict(category='room', nodes=[])
    if portal:
        data['semantic']['portals']['p'] = dict(connections=['r', 'other'], anchors=[])
    return data


def fixture_graph(data=None):
    torch.manual_seed(43)
    raw = graph(data or example_scene())
    schema = fit([raw])
    schema.update(object_labels=['chair'], object_to_label=[schema['labels'].index('chair')])
    g = inputs(raw, schema, torch.randn(len(raw['ids']), 8))
    return g, schema, raw['ids']


def task_for(schema, variant='e4_global_feedback', d=16, k=1):
    cfg = read_config(f'configs/static_map_h3/{variant}.json')['architecture']
    cfg.update(hidden_dim=32, memory_dim=d, edge_dim=8)
    cfg['global']['num_tokens'] = k
    return Tasks(schema, 8, cfg).eval()


@pytest.mark.parametrize('k', [1, 4])
def test_ut01_02_03_28_batch_boundaries(k):
    g, schema, ids = fixture_graph()
    task = task_for(schema, k=k)
    v = visible(g)
    assert not hasattr(v, 'label')
    with pytest.raises(TypeError):
        task.encoder(g)
    m = task.encoder(v)
    assert m.node_embeddings.shape == (len(ids), 16)
    assert m.region_tokens.shape == (3, 16)
    assert m.global_tokens.shape == (k, 16)
    assert m.region_node_index.tolist() == [ids.index('r')] * 2 + [ids.index('other')]
    assert torch.isfinite(m.node_embeddings).all() and torch.isfinite(m.global_tokens).all()
    torch.testing.assert_close(m.node_embeddings[ids.index('r')], m.region_tokens[:2].mean(0))
    changed = visible(dict(g, text=g['text'] * 10))
    for second in [v, changed]:
        a, b = task.encoder.batch([v, second])
        for key in ('node_embeddings', 'region_tokens', 'global_tokens'):
            torch.testing.assert_close(getattr(a, key), getattr(m, key))
    from dataclasses import replace

    with pytest.raises(ValueError):
        task.encoder(replace(v, node_batch=torch.ones_like(v.kind)))
    assert task.predict(m.node_embeddings, g['edge'])['x'].shape == g['x'].shape


def test_ut04_05_permutation():
    g, schema, ids = fixture_graph()
    task = task_for(schema)
    perm = torch.arange(len(ids)).flip(0)
    edge_perm = torch.randperm(len(g['rel']))
    changed = dict(g)
    for key in ('kind', 'categorical', 'text', 'x', 'valid', 'centroid', 'base_region'):
        changed[key] = g[key][perm]
    changed['edge'] = perm.argsort()[g['edge'][:, edge_perm]]
    for key in ('rel', 'e', 'ev', 'group'):
        changed[key] = g[key][edge_perm]
    m, n = task.encoder.batch([visible(g), visible(changed)])
    torch.testing.assert_close(n.node_embeddings, m.node_embeddings[perm], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(n.global_tokens, m.global_tokens, rtol=1e-5, atol=1e-5)
    for i in m.region_rows:
        torch.testing.assert_close(
            m.region_tokens[m.region_node_index == i],
            n.region_tokens[perm[n.region_node_index] == i],
            atol=1e-5,
            rtol=1e-5,
        )


def test_ut06_07_08_roomless():
    data = example()
    data['semantic']['regions'].clear()
    for row in data['geometry']['nodes'].values():
        row['regions'] = []
    for row in data['semantic']['entities'].values():
        row['region'] = None
    g, schema, ids = fixture_graph(data)
    m = task_for(schema).encoder(visible(g))
    assert m.region_tokens.shape == (0, 16) and m.global_valid
    assert torch.isfinite(m.global_tokens).all()
    t = build_targets(g, schema)
    assert t['coverage']['unassigned_objects'] == 5 and t['region']['counts'].numel() == 0
    with pytest.raises(ValueError, match='Empty'):
        visible(dict(g, kind=g['kind'][:0]))


def test_ut09_10_11_12_counts():
    g, schema, ids = fixture_graph()
    truth = build_targets(g, schema)
    assert truth['region']['known_empty'].tolist() == [False, True]
    assert truth['region']['count_valid'].all()
    t = build_targets(dict(g, label=torch.full_like(g['label'], -1)), schema)
    assert not t['region']['presence_valid'][0].any() and not t['global_']['count_valid'].any()
    s, r, other = map(ids.index, ('s0', 'r', 'other'))
    more = dict(
        g,
        edge=torch.cat([g['edge'], torch.tensor([[s, s], [r, other]])], 1),
        rel=torch.cat([g['rel'], torch.tensor([1, 1])]),
    )
    t = build_targets(more, schema)
    assert t['region']['counts'].tolist() == [[5], [1]] and t['global_']['counts'].item() == 5
    assert t['coverage']['multi_region_objects'] == 1
    data = example_scene()
    data['semantic']['entities']['another'] = data['semantic']['entities']['s0'].copy()
    g, schema, _ = fixture_graph(data)
    assert build_targets(g, schema)['global_']['counts'].item() == 6


def test_ut13_visible_routes_only_and_boundary():
    g, schema, ids = fixture_graph()
    m = clean_mask(g)
    m['held'] = (g['rel'] == RELATIONS.index('portal_region')) & (g['edge'][1] == ids.index('other'))
    task = task_for(schema, 'e1_no_global')
    other = dict(g, text=g['text'].clone())
    other['text'][ids.index('s0')] += torch.arange(8)

    def run(g, m=None):
        return task.encoder(visible(g, m)).node_embeddings[ids.index('other')]

    assert not torch.allclose(run(g), run(other))
    torch.testing.assert_close(run(g, m), run(other, m))
    change = dict(g, e=g['e'].masked_fill(m['held'][:, None], 999.0))
    torch.testing.assert_close(visible(g, m).edge_features, visible(change, m).edge_features)
    m['held'].fill_(True)
    routed = hierarchy(visible(g, m))
    assert not len(routed.up_message_index) and not len(routed.member_node_rows)
    assert task.encoder(visible(g, m)).region_node_index.tolist() == [ids.index('r'), ids.index('other')]
    data = example_scene(False)
    data['geometry']['nodes']['g1']['regions'] = ['other']
    data['semantic']['regions']['r']['nodes'].remove('g1')
    g, schema, ids = fixture_graph(data)
    v = visible(g)
    edge = v.edge_index[:, hierarchy(v).local_message_index]
    assert not ((edge[0] == ids.index('g0')) & (edge[1] == ids.index('g1'))).any()


def test_ut14_15_strict_and_geometry():
    from cognitive_vln.static_map.text import strip_features

    assert strip_features('Node type: region.\nFeatures: chair.') == 'Node type: region.'
    g, schema, ids = fixture_graph()
    g['strict_text'] = g['text'].clone()
    m = clean_mask(g)
    m['sem'][ids.index('s0')] = True
    m['fields'][ids.index('g0'), :3] = True
    a = visible(g, m, protocol=STRICT)
    changed = dict(g, text=torch.randn_like(g['text']), strict_text=g['strict_text'].clone())
    changed['strict_text'][ids.index('s0')] = 42
    b = visible(changed, m, protocol=STRICT)
    torch.testing.assert_close(a.text, b.text)
    assert not a.numeric_valid[ids.index('approach:s0:0'), :3].any()
    assert not a.edge_features[(a.edge_index == ids.index('g0')).any(0), :8].any()
    for mode in ABLATIONS:
        out = task_for(schema).encoder(visible(g, m, mode))
        assert torch.isfinite(out.node_embeddings).all()


def test_ut16_17_18_19_gradient_paths():
    g, schema, ids = fixture_graph()
    task = task_for(schema)
    m = task.encoder(visible(g))
    m.global_tokens.retain_grad()
    y = task.global_contents(m.global_tokens)[0].sum()
    y.backward(retain_graph=True)
    for p in [
        task.encoder.global_pool.queries,
        task.encoder.pool.queries,
        task.encoder.projection[0].weight,
    ]:
        assert p.grad.norm() > 0 and torch.isfinite(p.grad).all()
    task.zero_grad()
    m.global_tokens.grad = None
    m.node_embeddings[ids.index('approach:s0:0'), 0].backward()
    assert m.global_tokens.grad.norm() > 0 and task.encoder.global_pool.queries.grad.norm() > 0
    for variant in ('e3_global_readout', 'e5_no_refine'):
        task = task_for(schema, variant)
        m = task.encoder(visible(g))
        grad = torch.autograd.grad(
            m.node_embeddings[ids.index('approach:s0:0'), 0], m.global_tokens, allow_unused=True
        )[0]
        assert grad is None or grad.norm() == 0
        if variant == 'e3_global_readout':
            with torch.no_grad():
                task.encoder.global_output.bias.add_(100)
            other = task.encoder(visible(g))
            torch.testing.assert_close(other.node_embeddings, m.node_embeddings)
            assert not torch.allclose(other.global_tokens, m.global_tokens)


def test_ut20_passage_projection_and_symmetry():
    g, schema, ids = fixture_graph()
    t = build_targets(g, schema)
    assert t['region_pairs']['bucket'].tolist() == [0]
    for name in ('e1_no_global', 'e4_global_feedback'):
        m = task_for(schema, name).encoder(visible(g))
        assert build_targets(g, schema)['region_pairs']['bucket'].tolist() == [0]
        pairs = t['region_pairs']['pairs']
        r = m.node_embeddings[m.region_rows]
        torch.testing.assert_close(region_features(r, pairs), region_features(r, pairs.flip(0)))
    g, schema, _ = fixture_graph(example_scene(False))
    assert build_targets(g, schema)['region_pairs']['bucket'].tolist() == [4]
    data = example_scene()
    data['semantic']['regions']['third'] = dict(nodes=[])
    data['semantic']['portals']['p']['connections'].append('third')
    g, schema, _ = fixture_graph(data)
    assert build_targets(g, schema)['region_pairs']['bucket'].tolist() == [4] * 3


def test_ut21_22_fp32_ties():
    from cognitive_vln.static_map.scoring import similarity

    s = torch.tensor([[1.0, 1.0, 0.0], [1.0001, 1.0, 0.3]])
    pos = torch.tensor([[True, False, False]] * 2)
    result = ranking(s, pos)
    assert result['strict_top1'].tolist() == [0, 1]
    assert result['expected_top1'].tolist() == [0.5, 1]
    assert result['mrr_avg_rank'][0].item() == pytest.approx(2 / 3)
    for key, value in ranking(s.flip(1), pos.flip(1)).items():
        torch.testing.assert_close(value, result[key])
    g, schema, _ = fixture_graph()
    task = task_for(schema)
    z = torch.randn(len(g['kind']), 16)
    exact = task.link_score(z, g['edge'], g['rel'])
    with torch.autocast('cpu', torch.bfloat16):
        torch.testing.assert_close(exact, task.link_score(z, g['edge'], g['rel']), atol=0, rtol=0)
        assert similarity(s, s).dtype == torch.float32


def test_ut23_multi_positive():
    from cognitive_vln.static_map.candidates import Pools

    data = example_scene()
    data['semantic']['entities']['s0']['targets'].append(dict(node='g2', kind='near_landmark'))
    g, schema, ids = fixture_graph(data)
    t = build_targets(g, schema)['instance_pairs']
    mask = t['pairs'][0] == ids.index('s0')
    assert t['positive'][mask].sum() == 2
    assert set(t['pairs'][1, mask & t['positive']].tolist()).isdisjoint(
        t['pairs'][1, mask & ~t['positive']].tolist()
    )
    pools = Pools(g)
    for protocol in ('legacy_5', 'hard_same_region', 'hard_distance', 'all_same_type'):
        sets = pools.candidates(torch.arange(len(g['rel'])), protocol, 123)
        for (a, b), r, pos in zip(
            sets['pairs'].T.tolist(), sets['relation'].tolist(), sets['positive'].tolist()
        ):
            assert (b in pools.known[a, r]) == pos


def test_ut24_empty_loss_and_heads():
    g, schema, _ = fixture_graph(example())
    task = task_for(schema)
    t = build_targets(g, schema)
    cfg = read_config('configs/static_map_h3/e4_global_feedback.json')
    mask = clean_mask(g)
    m = task.encoder(visible(g, mask))
    ids = torch.arange(len(g['rel']))
    p = task.predict(m.node_embeddings, g['edge'])
    total, terms, n = losses(
        task,
        m,
        p,
        g,
        mask,
        ids,
        cfg['loss_weights'],
        None,
        True,
        sample_links(g, ids, 4, 12),
        t,
        balanced_pairs(t['region_pairs']['bucket'], 32, 2),
    )
    key = 'region_pair_region_only'
    assert n[key] == 0 and terms[key] == 0 and terms[key].requires_grad
    assert torch.isfinite(total)
    total.backward()
    assert task.contents.presence.weight.grad.norm() > 0
    assert task.semantic_output.weight.grad.norm() > 0 and task.link[-1].weight.grad.norm() > 0


def test_ut27_29_versions_and_fidelity(tmp_path):
    from cognitive_vln.static_map.inference import StaticMapEncoder
    from cognitive_vln.static_map.selection import select, winners
    from cognitive_vln.static_map.training import load_task

    path = tmp_path / 'wrong.pt'
    torch.save(dict(config=dict(version='static-map-local-region-1')), path)
    with pytest.raises(ValueError):
        load_task(path, 'cpu')
    with pytest.raises(ValueError):
        StaticMapEncoder(path, 'cpu')
    cfg = read_config('configs/static_map.json')['selection']
    good = dict(
        local=0.95,
        horizontal=0.1,
        hard=0.9,
        region_count_quality=0.8,
        region_presence_macro_f1=0.4,
        region_pair_region_only_macro_f1=0.5,
        global_f1=None,
    )
    bad = dict(good, hard=0.8, region_presence_macro_f1=0.9)
    rows = [
        dict(epoch=i + 1, selection=select(m, cfg, dict(metrics=good)), metrics=m)
        for i, m in enumerate((good, bad))
    ]
    assert winners(rows)['common'] == 1 and not rows[1]['selection']['qualified']


def test_ut25_26_30_resume_export(tmp_path, monkeypatch):
    """Use tiny synthetic buildings to exercise held-out evaluation without the real test set."""
    from cognitive_vln.static_map import inference, training
    from cognitive_vln.static_map.common import dump, load, read, save
    from cognitive_vln.static_map.compare import compare, select_pair
    from cognitive_vln.static_map.data import SPLITS, describe
    from cognitive_vln.static_map.text import CHECKPOINTS, DESCRIPTIONS

    raw = graph(example_scene())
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
    config = tmp_path / 'cfg.json'
    out = tmp_path / 'E1'
    device = torch.device('cpu')
    for i, (name, (repo, revision)) in enumerate(CHECKPOINTS.items()):
        dim = 4 + i
        meta = dict(
            checkpoint=repo,
            revision=revision,
            dimension=dim,
            frozen=True,
            pooling='attention mask mean excluding special tokens',
            normalization='L2',
        )
        save(
            tmp_path / f'{name}.pt',
            dict(
                metadata=meta,
                gallery=torch.randn(len(DESCRIPTIONS), dim),
                vectors=torch.randn(len(raw['ids']), dim),
            ),
        )
        settings = read_config('configs/static_map.json')
        settings['training'].update(epochs=1, precision='fp32')
        dump(config, settings)
        training.train(tmp_path, out, name, config, 173, device)
        training.train(tmp_path, out, name, config, 173, device, resume=True)
        settings['training']['learning_rate'] = 0.0001
        dump(config, settings)
        with pytest.raises(ValueError, match='differs'):
            training.train(tmp_path, out, name, config, 173, device, resume=True)
    select_pair(out, 173)
    for name in CHECKPOINTS:
        path = out / 'seed_173' / name
        result = path / 'evaluation_test.json'
        training.evaluate_checkpoint(tmp_path, path / 'best_common.pt', result, device)
        report = read(result)
        assert report['clean']['pooled']['object_category']['n'] == 5
        assert report['masked']['pooled']['object_category']['n'] == 5
        assert report['masked']['pooled']['kind_accuracy'] is None
        assert report['clean']['pooled']['region']['n'] == 2
        assert 'global' not in report['clean']['pooled']
    compare(out, tmp_path / 'comparison.md', 173)
    assert 'edgecoder' in (tmp_path / 'comparison.md').read_text()
    settings = read_config('configs/static_map_h3/e4_global_feedback.json')
    settings['training'].update(epochs=1, precision='fp32')
    settings['architecture'].update(hidden_dim=32, memory_dim=16)
    dump(config, settings)
    training.train(tmp_path, tmp_path / 'E4', 'neobert', config, 173, device)
    path = tmp_path / 'E4' / 'seed_173' / 'neobert'
    result = path / 'evaluation_test.json'
    training.evaluate_checkpoint(
        tmp_path,
        path / 'best_common.pt',
        result,
        device,
        predictions=path / 'predictions.jsonl',
        fusion=True,
        with_controls=True,
    )
    assert 'region_pair_with_global' in read(result)['clean']['pooled']
    dest = path / 'export'
    training.export(tmp_path, path / 'best_common.pt', dest, device)
    api = inference.StaticMapEncoder(dest / 'encoder_only.pt', 'cpu')
    assert not any(k.startswith('encoder.') for k in load(dest / 'decoder_only.pt')['state'])
    cache = load(tmp_path / 'neobert.pt')
    encoded = api.encode_graph(raw, cache['vectors'], cache['metadata'])
    exported = load(dest / 'memories' / 'map_test.pt')
    assert encoded['node_ids'] == exported['node_ids'] == raw['ids']
    for key in ('embeddings', 'region_tokens', 'region_node_index', 'global_tokens'):
        torch.testing.assert_close(encoded[key], exported[key])
    assert encoded['region_tokens'].shape == (3, 16)
    assert encoded['global_tokens'].shape == (1, 16)
    with pytest.raises(ValueError, match='revision'):
        api.encode_graph(raw, cache['vectors'], dict(cache['metadata'], revision='changed'))
    from cognitive_vln.static_map.compare import summarize

    summarize(tmp_path, tmp_path / 'summary.md', tmp_path / 'summary.csv', 'neobert', 'test')


def test_inconsistent_protocol_and_partial_mask():
    from cognitive_vln.static_map.config import validate

    for key, val in [('hidden_dim', 253), ('memory_dim', 0), ('region_layers', -1)]:
        cfg = read_config('configs/static_map.json')
        cfg['architecture'][key] = val
        with pytest.raises(ValueError):
            validate(cfg)
    cfg = read_config('configs/static_map.json')
    cfg['architecture']['global']['feedback'] = 'gated'
    with pytest.raises(ValueError):
        validate(cfg)
    cfg = read_config('configs/static_map.json')
    cfg['loss_weights']['global_presence'] = 1.0
    with pytest.raises(ValueError):
        validate(cfg)
    g, schema, _ = fixture_graph()
    m = clean_mask(g)
    m['held'][0] = True
    with pytest.raises(ValueError):
        visible(g, m)


def test_shared_parameters_and_token_budget():
    g, schema, ids = fixture_graph()
    torch.manual_seed(42)
    base = task_for(schema, 'e1_no_global')
    torch.manual_seed(42)
    full = task_for(schema)
    for k, param in base.named_parameters():
        torch.testing.assert_close(param, dict(full.named_parameters())[k], rtol=0, atol=0)
    data = example()
    for i in range(30):
        data['semantic']['entities'][f'copy{i}'] = data['semantic']['entities']['s0'].copy()
    g, schema, ids = fixture_graph(data)
    assert task_for(schema).encoder(visible(g)).region_node_index.tolist() == [ids.index('r')] * 4


def test_export_determinism_scope(monkeypatch):
    import os

    from cognitive_vln.static_map.scoring import reproducible_encoding

    previous = torch.get_deterministic_debug_mode()
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    with pytest.raises(RuntimeError, match='invalid map'):
        with reproducible_encoding():
            assert torch.are_deterministic_algorithms_enabled()
            assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
            with reproducible_encoding():
                assert torch.get_deterministic_debug_mode() == 2
            assert torch.are_deterministic_algorithms_enabled()
            raise RuntimeError('invalid map')
    assert torch.get_deterministic_debug_mode() == previous
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ


def test_a1_reports_no_untrained_global_probe():
    from cognitive_vln.static_map.evaluation import Metrics, add_heads

    g, schema, _ = fixture_graph()
    task = task_for(schema, 'a1_no_global_loss')
    memory = task.encoder(visible(g))
    weights = read_config('configs/static_map_h3/a1_no_global_loss.json')['loss_weights']
    report = Metrics()
    add_heads(report, task, memory, build_targets(g, schema), g, None, {}, None, weights)
    assert memory.global_valid and 'region' in report.data
    assert 'global' not in report.data and 'stats' not in report.data
