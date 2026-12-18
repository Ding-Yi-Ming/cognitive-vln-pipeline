"""CPU checks for the isolated static-map experiment."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from cognitive_vln.static_map.data import FIELDS, fit, graph, unique
from cognitive_vln.static_map.experiment import learning_rate
from cognitive_vln.static_map.metrics import classify, semantic_metrics
from cognitive_vln.static_map.model import ABLATIONS, Tasks, inputs, losses, masks, messages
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
    metric = classify(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 0]), 3)
    assert metric["accuracy"] == pytest.approx(2/3)
    assert metric["macro_f1"] == pytest.approx((2/3+1)/3)
    r = dict(z=torch.eye(2).repeat(2, 1), scene=torch.tensor([0, 0, 1, 1]),
             desc=torch.tensor([0, 1, 0, 1]))
    scores = semantic_metrics(r, torch.eye(2))
    assert scores["mrr"] == scores["top1"] == scores["gap"] == 1.
    assert 0 < learning_rate(1, 100) < learning_rate(5, 100)
    assert learning_rate(100, 100) == 0


def test_encoder_and_pretext_tasks():
    g, schema = batch()
    m = masks(g, 23)
    torch.manual_seed(19)
    task = Tasks(schema, 8)
    torch.manual_seed(19)
    other = Tasks(schema, 4)
    for (k, p), (key, q) in zip(task.named_parameters(), other.named_parameters()):
        assert k == key and p.data_ptr() != q.data_ptr()
        if "projection" not in k:
            assert torch.equal(p, q)
    del other
    z = task.encoder(g, m)
    assert z.shape == (17, 1024)
    pred = task.predict(z, g["edge"][:, m["held"]])
    loss = losses(g, m, pred)
    assert set(loss) == {"attr", "semantic", "relative", "edge"}
    sum(loss.values()).backward()
    assert task.encoder.projection[0].weight.grad.norm() > 0
    task.eval()
    with torch.inference_mode():
        for mode in ABLATIONS:
            output = task.encoder(g, m, mode)
            assert output.shape == z.shape and torch.isfinite(output).all()
        absent = {**g, "text": torch.randn_like(g["text"])}
        torch.testing.assert_close(task.encoder(g, m, "no_text"), task.encoder(absent, m, "no_text"))
        changed = {**g, "text": g["text"].masked_fill(m["sem"][:, None], 42)}
        torch.testing.assert_close(task.encoder(g, m), task.encoder(changed, m))
