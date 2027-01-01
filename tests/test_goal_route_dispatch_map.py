from types import SimpleNamespace

import pytest
import torch

import train_goal_route as training


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.map_encoder = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
        self.calls = 0

    def encode(self, memory):
        return SimpleNamespace(memory=memory)


def test_dispatch_gradients_accumulate_once_and_never_cross_steps(monkeypatch):
    from dataclasses import make_dataclass

    Memory = make_dataclass("Memory", ["native", "local"])
    model = Encoder().eval()
    scene = Memory(torch.eye(2, dtype=torch.float64), None)

    def encode(net, graph):
        net.calls += 1
        native = net.map_encoder(graph.native)
        return net.encode(Memory(native, net.map_encoder(native).tanh()))

    monkeypatch.setattr(training, "encode", encode)

    def microbatches(lookup):
        values = []
        for weight in (2., -1., .5):
            m = lookup(model, scene).memory
            loss = (weight*m.native.square() + m.local.exp()).sum()
            loss.backward()
            values.append(loss.item())
        return values

    expected = microbatches(encode)
    grad = model.map_encoder.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    shared = training.DispatchMap(model, scene)
    assert microbatches(shared) == expected
    assert model.map_encoder.weight.grad is None
    shared.backward()
    torch.testing.assert_close(model.map_encoder.weight.grad, grad)
    assert model.calls == 4
    with pytest.raises(ValueError):
        shared(model, scene)
    with torch.no_grad():
        model.map_encoder.weight.add_(.5)
    update = training.DispatchMap(model, scene)
    with pytest.raises(ValueError):
        update(model, Memory(scene.native, None))
    model.train()
    with pytest.raises(ValueError):
        update(model, scene)
    model.eval()
    with torch.no_grad(), pytest.raises(ValueError):
        update(model, scene)
    assert microbatches(update) != expected
    update.backward()
    assert model.calls == 5
