"""
Tests for the per-step runtimes MultiSampleDiffusionPlanner reports to nuPlan. Need nuplan-devkit (skipped
otherwise), no checkpoint or data.

    pytest tests/test_planner_report.py
"""
import pytest

pytest.importorskip("nuplan")

from unittest.mock import MagicMock

from diffusion_planner.planner import planner as planner_module
from diffusion_planner.scorer.planner import MultiSampleDiffusionPlanner, MultiSamplePlannerReport


def test_report_summary_has_sampling_and_selection_columns():
    report = MultiSamplePlannerReport(
        compute_trajectory_runtimes=[0.3, 0.2], sampling_runtimes=[0.1, 0.1], selection_runtimes=[0.15, 0.05])
    summary = report.compute_summary_statistics()  # what nuPlan writes to runner_report.parquet

    assert summary["selection_runtimes_mean"] == pytest.approx(0.1)
    assert summary["sampling_runtimes_median"] == pytest.approx(0.1)
    assert {"compute_trajectory_runtimes_mean", "sampling_runtimes_mean", "selection_runtimes_mean"} <= set(summary)


def test_generate_planner_report_clears_per_scenario():
    planner = MultiSampleDiffusionPlanner.__new__(MultiSampleDiffusionPlanner) # skip loading the checkpoint
    planner._compute_trajectory_runtimes = [0.3]
    planner._sampling_runtimes = [0.1]
    planner._selection_runtimes = [0.2]

    report = planner.generate_planner_report()
    assert report.sampling_runtimes == [0.1] and report.selection_runtimes == [0.2]

    empty = planner.generate_planner_report()
    assert empty.compute_trajectory_runtimes == empty.sampling_runtimes == empty.selection_runtimes == []


def test_model_is_built_in_initialize_not_in_the_constructor(monkeypatch):
    # nuPlan constructs one planner per scenario in the main process; a model in each runs it out of RAM
    build = MagicMock()
    monkeypatch.setattr(planner_module, "Diffusion_Planner", build)
    monkeypatch.setattr(planner_module, "DataProcessor", MagicMock())
    planner = planner_module.DiffusionPlanner(MagicMock(), None, MagicMock(), MagicMock())
    build.assert_not_called()

    planner.initialize(MagicMock())
    build.assert_called_once()


def test_multisample_planner_passes_sampler_encoding_to_selector(monkeypatch):
    import torch
    from types import SimpleNamespace
    from diffusion_planner.scorer import planner as multi_module

    planner = MultiSampleDiffusionPlanner.__new__(MultiSampleDiffusionPlanner)
    planner._planner, planner._K, planner._noise_scale, planner._steps = object(), 2, 1.5, 10
    planner._scenario = None
    planner._sampling_runtimes, planner._selection_runtimes = [], []
    planner._selector_prepared = False
    inputs = {"ego_current_state": torch.zeros(1, 10)}
    planner.planner_input_to_model_inputs = lambda current_input: inputs
    planner.observation_normalizer = lambda value: value
    planner.outputs_to_trajectory = lambda outputs, history: outputs["prediction"]
    candidates, encoding = torch.randn(1, 2, 1, 80, 4), torch.randn(1, 107, 192)
    sample = MagicMock(return_value=(candidates, encoding))
    monkeypatch.setattr(multi_module, "sample_candidates", sample)
    monkeypatch.setattr(multi_module, "InterpolatedTrajectory", lambda trajectory: trajectory)
    planner._selector = MagicMock()
    planner._selector.select.return_value = torch.tensor([1])
    current_input = SimpleNamespace(history=SimpleNamespace(ego_states=[]))

    result = planner.compute_planner_trajectory(current_input)

    assert sample.call_args.kwargs["return_encoding"] is True
    context = planner._selector.select.call_args.args[1]
    assert context.encoding is encoding and context.inputs is inputs
    assert torch.equal(result, candidates[:, 1])
    assert len(planner._sampling_runtimes) == len(planner._selection_runtimes) == 1
    # The selector is prepared once, on the first step, with that step's candidates and context
    assert planner._selector.prepare.call_count == 1
    assert planner._selector.prepare.call_args.args[1] is context
    planner.compute_planner_trajectory(current_input)
    assert planner._selector.prepare.call_count == 1
