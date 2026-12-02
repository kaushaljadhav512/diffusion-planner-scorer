"""
Tests for the per-step labels outside nuPlan: their reductions (metrics.py), the per-step targets, loss and metrics
(train.py), the step-sidecar dataset merge, the model's agg_tau / speed_skip_current, and a training smoke test.
Synthetic data, no nuPlan.

    pytest tests/test_per_step.py
"""
import numpy as np
import pytest
import torch

from diffusion_planner.scorer import train as train_module
from diffusion_planner.scorer.dataset import LabelDataset, find_samples
from diffusion_planner.scorer.metrics import (
    COMPARED, MAX_OVERSPEED, oncoming_run_distance, overspeed, reduce_per_step, speed_limit_compliance,
)
from diffusion_planner.scorer.model import Verifier
from diffusion_planner.scorer.model import AGENT_STEP_COLUMNS, ROAD_STEP_COLUMNS
from diffusion_planner.scorer.train import COLLISION, STEP_METRICS, TTC, auroc_ap, pair_loss, step_loss, step_targets

from test_sampling import _random_config, _scene_inputs
from test_verifier import _write_dataset

T = 41


@pytest.fixture(scope="module")
def config():
    return _random_config()


def _straight(K, step_m):
    """[K, T, 2] centres moving step_m metres per step along x."""
    return np.stack([np.arange(T)[None].repeat(K, 0) * step_m, np.zeros((K, T))], axis=-1)


def _per_step(K=1, **overrides):
    arrays = {
        "coll_fail": np.zeros((K, T)), "offroad": np.zeros((K, T), bool), "oncoming_run": np.zeros((K, T)),
        "ttc_fail": np.zeros((K, T), bool), "overspeed": np.zeros((K, T)),
    }
    arrays.update(overrides)
    return arrays


# ---------------------------------------------------------------------------------------------------------------
# Reductions (metrics.py)


@pytest.mark.parametrize("steps, expected", [(3, 1.0), (6, 0.5), (14, 0.0)])
def test_direction_thresholds(steps, expected):
    """0.5 m per step: 3 oncoming steps = 1.5 m (scores 1), 6 = 3 m (0.5), 14 = 7 m (0)."""
    oncoming = np.zeros((1, T), bool)
    oncoming[0, 10:10 + steps] = True
    run = oncoming_run_distance(_straight(1, 0.5), oncoming)
    assert reduce_per_step(_per_step(oncoming_run=run))[0, 2] == expected


def test_direction_run_resets_between_stretches():
    """Two 1.5 m stretches split by one step on route: PDM sums each stretch on its own, so it still scores 1."""
    oncoming = np.zeros((1, T), bool)
    oncoming[0, 5:8] = oncoming[0, 9:12] = True
    run = oncoming_run_distance(_straight(1, 0.5), oncoming)
    assert run.max() == pytest.approx(1.5)
    assert run[0, 8] == 0.0
    assert reduce_per_step(_per_step(oncoming_run=run))[0, 2] == 1.0


def test_direction_run_matches_pdm_split_sum():
    """Random masks: the max run equals PDM's max over np.split segments (PDMScorer's own computation)."""
    rng = np.random.default_rng(0)
    K = 50
    centers = np.cumsum(rng.uniform(0, 1, (K, T, 2)), axis=1)
    oncoming = rng.random((K, T)) < 0.4
    run = oncoming_run_distance(centers, oncoming)
    cum = np.zeros((K, T))
    cum[:, 1:] = np.linalg.norm(np.diff(centers, axis=1), axis=-1)
    cum[~oncoming] = 0.0
    for k in range(K):
        splits = np.split(cum[k], np.where(np.diff(oncoming[k]))[0] + 1)
        assert run[k].max() == pytest.approx(max(s.sum() for s in splits))


def test_reduce_collision_ttc_drivable():
    coll = np.zeros((3, T))
    coll[1, 20] = 0.5          # static object
    coll[2, 5], coll[2, 30] = 0.5, 1.0   # static, then an agent: the agent wins (PDM keeps the min score)
    offroad = np.zeros((3, T), bool)
    offroad[2, 40] = True
    ttc = np.zeros((3, T), bool)
    ttc[1, 3] = True
    m = reduce_per_step(_per_step(K=3, coll_fail=coll, offroad=offroad, ttc_fail=ttc))
    np.testing.assert_array_equal(m[:, 0], [1.0, 0.5, 0.0])
    np.testing.assert_array_equal(m[:, 1], [1.0, 1.0, 0.0])
    np.testing.assert_array_equal(m[:, 4], [1.0, 0.0, 1.0])
    assert np.isnan(m[:, 3]).all() and np.isnan(m[:, 6]).all()  # progress and comfort are not per step


def test_reduce_speed_matches_speed_limit_compliance():
    rng = np.random.default_rng(1)
    speeds = rng.uniform(5, 15, (4, T - 1))
    limits = np.where(rng.random((4, T - 1)) < 0.2, np.nan, 10.0)
    over = np.concatenate([np.zeros((4, 1)), overspeed(speeds, limits)], axis=1)  # as PDMCandidateScorer.per_step
    np.testing.assert_allclose(reduce_per_step(_per_step(K=4, overspeed=over))[:, 5],
                               speed_limit_compliance(speeds, limits))


def test_compared_columns():
    assert COMPARED == [0, 1, 2, 4, 5]


# ---------------------------------------------------------------------------------------------------------------
# Per-step targets, loss and metrics (train.py)


def _step_batch(B=2, K=3, match=(True, False)):
    batch = {
        "coll_fail": torch.zeros(B, K, T), "offroad": torch.zeros(B, K, T, dtype=torch.bool),
        "oncoming_run": torch.zeros(B, K, T), "ttc_fail": torch.zeros(B, K, T, dtype=torch.bool),
        "overspeed": torch.zeros(B, K, T), "match": torch.tensor(match),
    }
    batch["coll_fail"][0, 1, 10] = 1.0
    batch["oncoming_run"][0, 2, 12] = 2.5
    batch["overspeed"][0, 0, 5] = MAX_OVERSPEED / 2
    return batch


def test_step_targets_columns_and_mask():
    t = step_targets(_step_batch())
    target, mask = t["target"], t["mask"]
    assert target.shape == mask.shape == (2, 3, T, len(STEP_METRICS))
    assert target[0, 1, 10, STEP_METRICS.index("collision")] == 1.0
    assert target[0, 2, 12, STEP_METRICS.index("direction")] == 1.0
    assert target[0, 0, 5, STEP_METRICS.index("speed")] == pytest.approx(0.5)
    assert target[0, 0, 6, STEP_METRICS.index("speed")] == 1.0
    assert mask[1].sum() == 0                                    # unmatched replay: no per-step target
    assert mask[0, :, 0, STEP_METRICS.index("speed")].sum() == 0  # the current state has no speed-limit label
    assert mask[0, :, 0, STEP_METRICS.index("collision")].sum() == 3


def test_step_loss_rewards_right_logits_and_masks():
    batch = _step_batch()
    targets = step_targets(batch)
    right = torch.logit(targets["target"].clamp(1e-4, 1 - 1e-4))
    wrong = -torch.where(targets["target"] >= 0.5, 8.0, -8.0)
    loss = lambda logits: step_loss({"step_logits": logits}, targets, STEP_METRICS, [1.0] * 4)
    # The floor is the soft speed target's own entropy (one step at 0.5): ln 2 over the 120 masked speed steps
    assert loss(right) < np.log(2) / 120 + 0.01 < loss(wrong)
    # The unmatched sample never counts
    shuffled = right.clone()
    shuffled[1] = torch.randn_like(shuffled[1]) * 10
    assert loss(shuffled) == pytest.approx(loss(right).item())
    # pos_weight scales the failing steps' term
    heavy = step_loss({"step_logits": wrong}, targets, ["collision"], [10.0, 1, 1, 1])
    light = step_loss({"step_logits": wrong}, targets, ["collision"], [1.0, 1, 1, 1])
    assert heavy > light


def test_auroc_ap():
    scores = torch.tensor([0.1, 0.4, 0.35, 0.8])
    labels = torch.tensor([False, False, True, True])
    auroc, ap = auroc_ap(scores, labels)
    assert auroc == pytest.approx(0.75)          # sklearn's roc_auc_score on the same data
    assert ap == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert np.isnan(auroc_ap(scores, torch.zeros(4, dtype=torch.bool))[0])


# ---------------------------------------------------------------------------------------------------------------
# Model: agg_tau and speed_skip_current


def test_agg_tau_default_is_logsumexp_and_smaller_tau_cuts_the_offset(config):
    """All 41 step logits at -5: plain logsumexp gives failure logit -5 + log 41; tau = 0.2 gives -5 + 0.2 log 41."""
    torch.manual_seed(0)
    inputs = _scene_inputs(config, batch=1)
    candidates = torch.zeros(1, 2, 80, 4)
    candidates[..., 0] = torch.linspace(0, 20, 80)
    candidates[..., 2] = 1.0
    for tau, offset in ((1.0, np.log(41)), (0.2, 0.2 * np.log(41))):
        model = Verifier(config, arch="timestep", agg_tau=tau).eval()
        assert model.hparams["agg_tau"] == tau
        with torch.no_grad():
            model.step_head.weight.zero_()
            model.step_head.bias.fill_(-5.0)
            logits = model(inputs, candidates)
        # pass logit = -(failure logit)
        np.testing.assert_allclose(-logits[0, :, 0].numpy(), -5.0 + offset, rtol=1e-5)


def test_speed_skip_current_ignores_step_zero(config):
    torch.manual_seed(0)
    inputs = _scene_inputs(config, batch=1)
    candidates = torch.zeros(1, 1, 80, 4)
    candidates[..., 2] = 1.0
    out = {}
    for skip in (False, True):
        model = Verifier(config, arch="timestep", speed_skip_current=skip).eval()

        def head(module, inputs, output):
            y = torch.zeros_like(output)
            y[..., -1] = 10.0
            y[:, 0, -1] = -10.0   # the current state violates, every future step complies
            return y

        model.step_head.register_forward_hook(head)
        with torch.no_grad():
            out[skip] = torch.sigmoid(model(inputs, candidates)[0, 0, 5]).item()
    assert out[False] == pytest.approx(40 / 41, abs=1e-3)
    assert out[True] == pytest.approx(1.0, abs=1e-3)


def test_old_checkpoint_hparams_still_load(config):
    """Checkpoints from before agg_tau / speed_skip_current have neither key and keep the old behaviour."""
    hparams = {"depth": 2, "num_heads": 6, "dropout": 0.1, "use_scene": True, "num_outputs": 7, "arch": "timestep",
               "geom_head": False, "step_lane": "none"}
    model = Verifier(config, **hparams)
    assert model.agg_tau == 1.0 and model.speed_skip_current is False
    assert model.step_heads == "shared" and hasattr(model, "step_head")


# ---------------------------------------------------------------------------------------------------------------
# Grouped step heads (--step-heads grouped) and the pairwise loss (--pair-weight)


class _Const(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)

    def forward(self, x):
        return self.values.expand(*x.shape[:-1], len(self.values))


def test_grouped_step_heads_fill_the_shared_columns(config):
    """Agent outputs land in the collision and TTC columns, road outputs in drivable, direction and speed limit."""
    model = Verifier(config, arch="timestep", step_heads="grouped").eval()
    assert AGENT_STEP_COLUMNS == (STEP_METRICS.index("collision"), STEP_METRICS.index("ttc"))
    assert ROAD_STEP_COLUMNS == tuple(STEP_METRICS.index(n) for n in ("drivable", "direction", "speed"))
    model.agent_step_head, model.road_step_head = _Const([1.0, 2.0]), _Const([3.0, 4.0, 5.0])
    step = model._step_logits(torch.zeros(2, 41, config.hidden_dim))
    assert step.shape == (2, 41, 5)
    assert step[0, 0].tolist() == [1.0, 3.0, 4.0, 2.0, 5.0]


def test_grouped_step_heads_train_both_groups(config):
    model = Verifier(config, arch="timestep", step_heads="grouped", agg_tau=0.2)
    torch.manual_seed(0)
    inputs = _scene_inputs(config, batch=2)
    candidates = torch.zeros(2, 3, 80, 4)
    candidates[..., 0] = torch.linspace(0, 20, 80)
    candidates[..., 2] = 1.0
    logits, aux = model(inputs, candidates, return_aux=True)
    assert logits.shape == (2, 3, 7) and aux["step_logits"].shape == (2, 3, 41, 5)
    (aux["step_logits"][..., 0].sum() + aux["step_logits"][..., 1].sum()).backward()
    assert model.agent_step_head.fc2.weight.grad.abs().sum() > 0
    assert model.road_step_head.fc2.weight.grad.abs().sum() > 0
    assert model.hparams["step_heads"] == "grouped" and not hasattr(model, "step_head")


def _pair_batch(collision, ttc=None):
    target = torch.ones(1, len(collision), 7)
    target[0, :, COLLISION] = torch.tensor(collision)
    if ttc is not None:
        target[0, :, TTC] = torch.tensor(ttc)
    return target


def test_pair_loss_orders_safer_candidates_first():
    target = _pair_batch([1.0, 0.0, 0.5])            # 0 safe, 1 hits an agent, 2 hits an object
    logits = torch.zeros(1, 3, 7)
    right, wrong = logits.clone(), logits.clone()
    right[0, :, COLLISION] = torch.tensor([5.0, -5.0, 0.0])
    wrong[0, :, COLLISION] = torch.tensor([-5.0, 5.0, 0.0])
    assert pair_loss(right, target, ["collision"]) < 0.05 < 3.0 < pair_loss(wrong, target, ["collision"])
    # Equal logits: softplus(0) = ln 2 on every pair
    assert pair_loss(logits, target, ["collision"]).item() == pytest.approx(np.log(2))
    # The TTC column only counts with "ttc"
    assert pair_loss(right, target, ["ttc"]).item() == 0.0


def test_pair_loss_without_pairs_is_zero_with_a_graph():
    logits = torch.randn(2, 4, 7, requires_grad=True)
    loss = pair_loss(logits, torch.ones(2, 4, 7), ["collision", "ttc"])
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None


def test_pair_loss_skips_samples_without_pairs():
    """A tied sample does not dilute the mean: two samples, one mixed, give the mixed sample's loss."""
    target = torch.cat([_pair_batch([1.0, 0.0]), torch.ones(1, 2, 7)])
    logits = torch.zeros(2, 2, 7)
    assert pair_loss(logits, target, ["collision"]).item() == pytest.approx(np.log(2))


# ---------------------------------------------------------------------------------------------------------------
# Step sidecar: dataset merge and a training smoke test


def _write_step_sidecar(labels, side, K=4, match=True):
    rng = np.random.default_rng(0)
    for f in find_samples(labels):
        coll = np.zeros((K, T), np.float16)
        coll[0, rng.integers(1, T)] = 1.0
        out = side / f.parent.name
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f.name, coll_fail=coll, contact=np.zeros((K, T), bool), offroad=np.zeros((K, T), bool),
                 multiple_lanes=np.zeros((K, T), bool), oncoming=np.zeros((K, T), bool),
                 oncoming_run=np.zeros((K, T), np.float16), ttc_fail=coll > 0, ttc_offset=np.full((K, T), 4, np.int8),
                 overspeed=np.zeros((K, T), np.float16), coll_type=np.full(K, -1, np.int8),
                 coll_xy=np.full((K, 2), np.nan, np.float32), match=np.bool_(match), max_diff=np.float32(0))


def test_dataset_merges_sidecars(tmp_path, config):
    _write_dataset(tmp_path / "labels", config, n_scenarios=1, steps=2)
    _write_step_sidecar(tmp_path / "labels", tmp_path / "step")
    epcv = tmp_path / "epcv"
    for f in find_samples(tmp_path / "labels"):
        (epcv / f.parent.name).mkdir(parents=True, exist_ok=True)
        np.savez(epcv / f.parent.name / f.name, ego_speed=np.float32(3.0), progress_route=np.zeros(4, np.float32))
    files = find_samples(tmp_path / "labels")
    item = LabelDataset(files, [epcv, tmp_path / "step"])[0]
    assert item["ego_speed"].dtype == torch.float32 and item["ego_speed"].shape == () and item["ego_speed"].item() == 3.0
    assert item["match"].shape == ()
    assert item["coll_fail"].dtype == torch.float32 and item["coll_fail"].shape == (4, T)
    assert item["offroad"].dtype == torch.bool and item["match"].item() is True
    # A single dir still works, as before
    assert set(LabelDataset(files, epcv)[0]) >= {"ego_speed", "progress_route"}


def test_train_with_step_loss_runs(tmp_path, config):
    _write_dataset(tmp_path / "labels", config, n_scenarios=4, steps=4)
    _write_step_sidecar(tmp_path / "labels", tmp_path / "step")
    args = train_module.parse_args([
        "--data", str(tmp_path / "labels"), "--out", str(tmp_path / "run"), "--overfit", "16", "--arch", "timestep",
        "--epochs", "2", "--batch-size", "8", "--num-workers", "0", "--device", "cpu",
        "--sidecar", str(tmp_path / "step"), "--step-weight", "1", "--agg-tau", "0.2", "--speed-skip-current",
        "--step-pos-weight", "3", "1", "1", "2",
    ])
    best = train_module.run(args, config=config)
    assert np.isfinite(best["step/loss"])
    assert 0.0 <= best["step/collision/auroc"] <= 1.0
    assert "collision/pair_acc_mixed" in best
    checkpoint = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    assert checkpoint["hparams"]["agg_tau"] == 0.2 and checkpoint["hparams"]["speed_skip_current"] is True


def test_train_with_grouped_heads_and_pair_loss_runs(tmp_path, config):
    _write_dataset(tmp_path / "labels", config, n_scenarios=4, steps=4)
    _write_step_sidecar(tmp_path / "labels", tmp_path / "step")
    args = train_module.parse_args([
        "--data", str(tmp_path / "labels"), "--out", str(tmp_path / "run"), "--overfit", "16", "--arch", "timestep",
        "--epochs", "2", "--batch-size", "8", "--num-workers", "0", "--device", "cpu",
        "--sidecar", str(tmp_path / "step"), "--step-weight", "1", "--step-metrics", "collision", "ttc",
        "--agg-tau", "0.2", "--step-heads", "grouped", "--pair-weight", "1", "--pair-metrics", "collision", "ttc",
    ])
    best = train_module.run(args, config=config)
    assert np.isfinite(best["loss"])
    checkpoint = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    assert checkpoint["hparams"]["step_heads"] == "grouped"
    assert any(k.startswith("agent_step_head.") for k in checkpoint["state_dict"])
    if np.isfinite(train_module.pair_score(best)):
        assert (tmp_path / "run" / "best_pair.pt").exists() and (tmp_path / "run" / "best_pair_metrics.json").exists()


def test_step_drivable_conflicts_with_analytic(tmp_path, config):
    _write_dataset(tmp_path / "labels", config, n_scenarios=1, steps=2)
    _write_step_sidecar(tmp_path / "labels", tmp_path / "step")
    args = train_module.parse_args([
        "--data", str(tmp_path / "labels"), "--out", str(tmp_path / "run"), "--arch", "timestep", "--overfit", "2",
        "--sidecar", str(tmp_path / "step"), "--step-weight", "1", "--analytic-weight", "1", "--device", "cpu",
    ])
    with pytest.raises(AssertionError, match="drivable"):
        train_module.run(args, config=config)
