"""Experiment 4: fixed-shape graph replay must refresh inputs and preserve normal output ownership."""
import numpy as np
import pytest
import torch

from diffusion_planner.scorer.cuda_graph_verifier import CudaGraphTimestepNetwork
from diffusion_planner.scorer.lane_features import step_lane_features
from diffusion_planner.scorer.model import HORIZON, Verifier
from test_sampling import _random_config, _scene_inputs
from test_lane_features import _inputs, _plans


def _fixture(device, batch=1):
    torch.manual_seed(23)
    config = _random_config()
    model = Verifier(config, arch="timestep", step_lane="scalars").to(device).eval()
    model.prune_lanes = True
    inputs = _scene_inputs(config, batch=batch)
    inputs.update(_inputs(batch=batch))
    inputs = {key: value.to(device) for key, value in inputs.items()}
    plans = _plans([0.0, 3.5], batch=batch).to(device)
    return model, inputs, plans


def _network_inputs(model, inputs, plans, encoding):
    memory, mask = model.encode(inputs, encoding)
    scalars = step_lane_features(inputs, plans, HORIZON, prune=True)["scalars"]
    return memory, mask, plans, scalars


def test_separated_network_matches_full_forward():
    model, inputs, plans = _fixture("cpu", batch=2)
    runner = CudaGraphTimestepNetwork(model)
    with torch.no_grad():
        encoding = model.encoder(inputs)["encoding"]
        expected = model(inputs, plans, encoding=encoding, return_aux=True)
        actual = runner.eager(*_network_inputs(model, inputs, plans, encoding))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert "timestep_runner" not in model.hparams


def test_graph_rejects_cpu_inputs_and_wrong_architecture():
    model, inputs, plans = _fixture("cpu")
    runner = CudaGraphTimestepNetwork(model)
    with torch.no_grad():
        args = _network_inputs(model, inputs, plans, model.encoder(inputs)["encoding"])
        with pytest.raises(ValueError, match="CUDA device"):
            runner.prepare(*args)
    model.step_lane = "segments"
    with pytest.raises(ValueError, match="step_lane=scalars"):
        CudaGraphTimestepNetwork(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_refreshes_inputs_preserves_outputs_and_rejects_signature_changes():
    model, inputs, plans = _fixture("cuda")
    runner = CudaGraphTimestepNetwork(model)
    keys = set(model.state_dict())
    with torch.no_grad():
        encoding = model.encoder(inputs)["encoding"]
        args = _network_inputs(model, inputs, plans, encoding)
        with pytest.raises(RuntimeError, match="prepare"):
            runner(*args)
        runner.prepare(*args)
        first = runner(*args)
        torch.testing.assert_close(first, runner.eager(*args), atol=1e-5, rtol=1e-5)
        saved = (first[0].clone(), {key: value.clone() for key, value in first[1].items()})

        # Change scene/route/padding, encoding, candidate kinematics and scalar lane features.
        changed = {key: value.clone() for key, value in inputs.items()}
        changed["ego_current_state"][:, 4] += 2
        changed["neighbor_agents_past"][:, 2:] = 0
        changed["route_lanes"].zero_()
        changed["lanes"][:, 1:] = 0
        new_plans = plans.clone()
        new_plans[:, 0, :, 1] += 6
        new_encoding = model.encoder(changed)["encoding"]
        expected = model(changed, new_plans, encoding=new_encoding, return_aux=True)
        model.timestep_runner = runner
        actual = model(changed, new_plans, encoding=new_encoding, return_aux=True)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        assert not torch.equal(actual[0], first[0])
        torch.testing.assert_close(first, saved, atol=0, rtol=0)
        assert set(model.state_dict()) == keys
        wrong_shape = (*args[:2], plans[:, :1], args[3][:, :1])
        with pytest.raises(ValueError, match="signature"):
            runner(*wrong_shape)
        model.train()
        with pytest.raises(ValueError, match="eval mode"):
            runner(*args)
        model.eval()
    with pytest.raises(ValueError, match="gradients disabled"):
        runner(*args)


def _selectors(monkeypatch, device, **fast):
    """A plain VerifierSelector and one with the given speed options, each on its own copy of the same model."""
    import copy
    from types import SimpleNamespace
    from diffusion_planner.scorer.selectors import SelectionContext, VerifierExpertProgressSelector

    model, inputs, plans = _fixture(device)
    model.prune_lanes = False
    models = iter([model, copy.deepcopy(model)])
    monkeypatch.setattr(Verifier, "load", lambda *args, **kwargs: next(models))
    plain = VerifierExpertProgressSelector("unused", "unused", device=device)
    faster = VerifierExpertProgressSelector("unused", "unused", device=device, **fast)
    car = SimpleNamespace(rear_axle_velocity_2d=SimpleNamespace(x=5.0))
    planner_input = SimpleNamespace(history=SimpleNamespace(current_state=[SimpleNamespace(dynamic_car_state=car)]))
    context = SelectionContext(inputs=inputs, planner_input=planner_input)
    return plain, faster, plans, context


def test_selector_cuda_graph_is_a_no_op_on_cpu(monkeypatch):
    plain, faster, plans, context = _selectors(monkeypatch, "cpu", prune_lanes=True, cuda_graph=True)
    candidates = plans[:, :, None]                                          # [B, K, P = 1, T, 4]
    faster.prepare(candidates, context)
    assert faster._model.timestep_runner is None and faster.preparation is None
    assert torch.equal(faster.select(candidates, context), plain.select(candidates, context))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_selector_with_pruning_and_graph_matches_plain_selector(monkeypatch):
    plain, faster, plans, context = _selectors(monkeypatch, "cuda", prune_lanes=True, cuda_graph=True)
    candidates = plans[:, :, None]
    faster.prepare(candidates, context)
    assert faster._model.timestep_runner is not None and faster.preparation["K"] == plans.shape[1]
    torch.manual_seed(3)
    for step in range(5):                                                   # later steps: new plans, same shapes
        step_candidates = candidates + 0.3 * step * torch.randn_like(candidates)
        step_candidates[..., 2:] = candidates[..., 2:]                      # keep valid headings
        expected = plain.select(step_candidates, context)
        assert torch.equal(faster.select(step_candidates, context), expected)
        np.testing.assert_allclose(faster.last_scores, plain.last_scores, atol=1e-5, rtol=1e-5)
