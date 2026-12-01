"""
Train the verifier on recorded labels (task 2.12).

    python -m diffusion_planner.scorer.train --data $NUPLAN_HOME/labels/train-labels-2k --out runs/verifier
    python -m diffusion_planner.scorer.train --data ... --overfit 100      # sanity check: regret should go to ~0
    python -m diffusion_planner.scorer.train --data ... --no-scene         # trajectory-only ablation (3.3)
    python -m diffusion_planner.scorer.train --data ... --labels cv        # constant-velocity labels (3.2)
    python -m diffusion_planner.scorer.train --data ... --objective classify   # one score per candidate, no metrics
    python -m diffusion_planner.scorer.train --data ... --train-frac 0.25 --split-seed 0   # learning curve point
    python -m diffusion_planner.scorer.train --data ... --arch timestep    # one query token per scored state
    python -m diffusion_planner.scorer.train --data ... --arch timestep --step-lane scalars   # + local lane features

Loss: BCE per metric against the PDM labels (soft targets), optionally plus a listwise ranking loss on the combined
score. The timestep arch adds a smooth-L1 loss on its raw progress (in units of PROGRESS_SCALE metres) against the
labels' raw progress, weighted by --progress-weight. Every epoch reports, on the held-out scenarios, against the oracle's combined score (the selection target):

    top1    fraction of samples where the pick is among the best candidates (ties count)
    regret  mean of (best combined score - combined score of the pick)

Dense analytic drivable-area labels (timestep arch, --analytic-weight / --analytic-only): for every scored state
and every corner of ego's box, the distance outside DP's input lane polygons (analytic_metrics), computed on the
GPU per batch. They train the per-step drivable-area failure logit (the one the smooth max reads); optionally also a
per-corner off-lane logit and the step's overshoot in metres (geom_head, --corner-weight / --margin-weight). --analytic-only trains on them alone (pretraining);
--init-from then fine-tunes on the PDM labels.

Per-step PDM labels (timestep arch, --step-weight, a sidecar from scripts/make_step_sidecar.py among --sidecar): BCE
of each per-step logit the metrics aggregate (collision, drivable area, driving direction and TTC failure; speed-limit
compliance) against PDM's own per-step label, on samples whose replay matched (step_targets). Pair with --agg-tau
below 1 so the smooth max over 41 steps does not inflate the candidate failure logit by log(41).

for the verifier, First (candidate 0), Random (expected value), and PDM (argmax of the constant-velocity labels,
i.e. what PDMSpeedLimitSelector picks). "informative" restricts to samples whose candidates are not all tied.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from diffusion_planner.scorer.analytic_metrics import corner_lane_distance_torch
from diffusion_planner.scorer.lane_features import STEP_LANE_MODES
from diffusion_planner.scorer.dataset import LabelDataset, find_samples, split_by_scenario, subsample_scenarios
from diffusion_planner.scorer.metrics import DIRECTION_COMPLIANCE_THRESHOLD, MAX_OVERSPEED, METRICS, combined_score
from diffusion_planner.scorer.model import ANY_STEP, ARCHS, HORIZON, PROB_EPS, PROGRESS, PROGRESS_SCALE, \
    STEP_HEAD_MODES, Verifier
from diffusion_planner.scorer.route_progress import constant_velocity_expert, expert_progress_score

ROOT = Path(__file__).resolve().parents[2]
TIE_TOLERANCE = 1e-6
DRIVABLE = METRICS.index("drivable_area")
DRIVABLE_STEP = ANY_STEP.index(DRIVABLE)     # column of the drivable-area failure logit in the per-step logits
ANALYTIC_TOLERANCE = 0.2  # [m] a corner this close to a lane polygon counts as inside (closes the slivers between
                          # rebuilt neighbouring lane polygons, see analytic_metrics.drivable_area_compliance)
MARGIN_CLIP = 2.0         # [m] overshoot target clipped here
COLLISION, TTC = METRICS.index("no_at_fault_collision"), METRICS.index("ttc")
# Per-step labels, in the column order of the timestep arch's per-step logits (ANY_STEP failures, then speed limit)
STEP_METRICS = ["collision", "drivable", "direction", "ttc", "speed"]
FAILURE_STEP_METRICS = STEP_METRICS[:len(ANY_STEP)]


def selection_metrics(true_scores: torch.Tensor, picks: torch.Tensor) -> Dict[str, float]:
    """
    Args:
        true_scores: [N, K] target combined scores
        picks: [N] chosen candidate per sample

    Returns:
        top1, regret (means over samples)
    """
    best = true_scores.max(dim=1).values
    picked = true_scores.gather(1, picks[:, None].long())[:, 0]
    return {"top1": (picked >= best - TIE_TOLERANCE).float().mean().item(), "regret": (best - picked).mean().item()}


def random_metrics(true_scores: torch.Tensor) -> Dict[str, float]:
    """Expected top1 / regret of a uniformly random pick."""
    best = true_scores.max(dim=1, keepdim=True).values
    return {"top1": (true_scores >= best - TIE_TOLERANCE).float().mean().item(),
            "regret": (best - true_scores).mean().item()}


def first_max(scores: torch.Tensor) -> torch.Tensor:
    """Argmax with ties to the lowest index (candidate 0 when all tie), as the PDM selectors do."""
    best = scores.max(dim=1, keepdim=True).values
    return (scores >= best - TIE_TOLERANCE).float().argmax(dim=1)


def loss_fn(logits: torch.Tensor, metrics: torch.Tensor, rank_weight: float, rank_temperature: float,
            gate: torch.Tensor = None) -> torch.Tensor:
    """
    Args:
        logits: [B, K, M] verifier output
        metrics: [B, K, M] target metric values in [0, 1]
        gate: [B, K] extra multiplier on both combined scores (--progress-mode ep_cv: ego_is_making_progress)
    """
    loss = F.binary_cross_entropy_with_logits(logits, metrics)
    if rank_weight > 0:
        # Listwise: the softmax over candidates of the predicted combined score should match the target's
        g = 1.0 if gate is None else gate
        predicted = combined_score(torch.sigmoid(logits)) * g / rank_temperature
        target = F.softmax(combined_score(metrics) * g / rank_temperature, dim=1)
        loss = loss + rank_weight * -(target * F.log_softmax(predicted, dim=1)).sum(dim=1).mean()
    return loss


def apply_progress_mode(logits: torch.Tensor, batch, labels: str, mode: str):
    """
    The training target and the model's progress column under --progress-mode.
        pdm:   the labels as recorded (PDM's progress, normalized by the best candidate); logits unchanged; no gate
        ep_cv: progress = min(1, max(raw, 2 m) / max(E, 2 m)) on the computed route progress (sidecar progress_route)
               against E = the simulated ego's speed x 4 s (sidecar ego_speed), in both the target and the model's
               progress column (so progress is never learned), plus ego_is_making_progress as a gate
    Returns: logits, target metrics [B, K, M], gate [B, K] or None
    """
    metrics = batch[f"metrics_{labels}"]
    if mode == "pdm":
        return logits, metrics, None
    ratio, making = expert_progress_score(batch["progress_route"], constant_velocity_expert(batch["ego_speed"]))
    target = metrics.clone()
    target[..., PROGRESS] = ratio
    logits = logits.clone()
    logits[..., PROGRESS] = torch.logit(ratio, eps=PROB_EPS)
    return logits, target, making


def classify_loss(scores: torch.Tensor, metrics: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Classifier objective (--objective classify): no metric heads, one score per candidate.

    Args:
        scores: [B, K] predicted score per candidate
        metrics: [B, K, M] target metric values; only their combined score is used

    Returns:
        cross-entropy between softmax(scores) and softmax(target combined score / temperature) over the K candidates,
        averaged over samples whose candidates are not all tied (a tied sample says nothing about which is best)
    """
    target_scores = combined_score(metrics)
    informative = (target_scores.max(dim=1).values - target_scores.min(dim=1).values) > TIE_TOLERANCE
    if not informative.any():
        return scores.sum() * 0.0
    target = F.softmax(target_scores[informative] / temperature, dim=1)
    return -(target * F.log_softmax(scores[informative], dim=1)).sum(dim=1).mean()


def analytic_targets(batch) -> Dict[str, torch.Tensor]:
    """Dense analytic drivable-area targets of a batch: corner_off [B, K, T, 4], step_off [B, K, T], margin [B, K, T],
    valid [B] (scenes with at least one lane)."""
    distance = corner_lane_distance_torch(batch["inputs"]["lanes"], batch["candidates"], horizon=HORIZON)
    valid = torch.isfinite(distance).flatten(1).all(dim=1)
    corner_off = (distance > ANALYTIC_TOLERANCE).float()
    margin = distance.clamp(0.0, MARGIN_CLIP).amax(dim=-1)
    return {"corner_off": corner_off, "step_off": corner_off.amax(dim=-1), "margin": margin, "valid": valid}


def analytic_loss(aux: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], corner_weight: float = 0.0,
                  margin_weight: float = 0.0) -> torch.Tensor:
    """
    BCE of the per-step drivable-area failure logit (the one the smooth max reads) against "some corner off the lanes
    at this step", over scenes with lanes. Optional geom_head terms: per-corner off-lane BCE (corner_weight) and smooth
    L1 on the step's overshoot outside the lanes [m] (margin_weight; 0 for every on-lane step).
    """
    v = targets["valid"]
    if not v.any():
        return aux["step_logits"].sum() * 0.0
    loss = F.binary_cross_entropy_with_logits(aux["step_logits"][v][..., DRIVABLE_STEP], targets["step_off"][v])
    if corner_weight > 0:
        loss = loss + corner_weight * F.binary_cross_entropy_with_logits(aux["geom"][v][..., :4],
                                                                         targets["corner_off"][v])
    if margin_weight > 0:
        loss = loss + margin_weight * F.smooth_l1_loss(aux["geom"][v][..., 4], targets["margin"][v])
    return loss


def step_targets(batch) -> Dict[str, torch.Tensor]:
    """
    Per-step targets of a batch from the step sidecar, columns in STEP_METRICS order:
        collision  PDM's at-fault failure (0, 0.5 static object, 1 agent)
        drivable   a corner off the drivable area
        direction  the current oncoming stretch has reached DIRECTION_COMPLIANCE_THRESHOLD (PDM: below it scores 1)
        ttc        PDM's TTC check fails
        speed      compliance clip(1 - overspeed / MAX_OVERSPEED, 0, 1), which averages to the speed-limit label
    Returns: target [B, K, T, 5], mask [B, K, T, 5] (1 where a target counts: matched replay; speed skips step 0, the
    current state, which the label does not score)
    """
    target = torch.stack([
        batch["coll_fail"],
        batch["offroad"].float(),
        (batch["oncoming_run"] >= DIRECTION_COMPLIANCE_THRESHOLD).float(),
        batch["ttc_fail"].float(),
        (1.0 - batch["overspeed"] / MAX_OVERSPEED).clamp(0.0, 1.0),
    ], dim=-1)
    mask = batch["match"].float()[:, None, None, None].expand_as(target).clone()
    mask[:, :, 0, STEP_METRICS.index("speed")] = 0.0
    return {"target": target, "mask": mask}


def step_loss(aux: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], metrics, pos_weight) -> torch.Tensor:
    """
    Sum over the chosen STEP_METRICS of the masked mean BCE of its per-step logit (aux["step_logits"] [B, K, T, 5]).
    pos_weight: one weight per failure metric (FAILURE_STEP_METRICS), on the failing steps; speed has none.
    """
    logits = aux["step_logits"]
    weights = logits.new_tensor(list(pos_weight) + [1.0])
    bce = F.binary_cross_entropy_with_logits(logits, targets["target"], pos_weight=weights, reduction="none")
    loss = logits.sum() * 0.0
    for name in metrics:
        c = STEP_METRICS.index(name)
        m = targets["mask"][..., c]
        loss = loss + (bce[..., c] * m).sum() / m.sum().clamp_min(1.0)
    return loss


def auroc_ap(scores: torch.Tensor, labels: torch.Tensor):
    """Area under the ROC curve and average precision of scores [N] for bool labels [N]; NaN without both classes."""
    labels = labels.bool()
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = scores.double().argsort()
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    auroc = (ranks[labels].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    hits = labels[order.flip(0)].double()
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1, dtype=torch.float64)
    return auroc, (precision * hits).sum().item() / n_pos


def to_device(batch, device):
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch.to(device) if isinstance(batch, torch.Tensor) else batch


PAIR_METRICS = {"collision": COLLISION, "ttc": TTC}


def pair_loss(logits: torch.Tensor, target: torch.Tensor, metrics) -> torch.Tensor:
    """
    Within-scene pairwise loss (--pair-weight): for each metric in metrics (PAIR_METRICS names) and each pair (i, j)
    of candidates of one sample whose target labels differ (i safer: label_i > label_j), softplus(p_j - p_i) on the
    pass logits p, so every safer candidate's pass logit is pushed above every less safe one's. Mean over a sample's
    pairs, then over the samples that have any; 0 (with a graph) for a batch without pairs.

    Args:
        logits: [B, K, M] verifier output (pass logits)
        target: [B, K, M] target metric values (1 pass, 0.5 static object for collision, 0 fail)
    """
    loss = logits.sum() * 0.0
    for name in metrics:
        c = PAIR_METRICS[name]
        p, label = logits[..., c], target[..., c]
        safer = (label[:, :, None] - label[:, None, :]) > TIE_TOLERANCE    # [B, i, j]: i safer than j
        n = safer.sum(dim=(1, 2))
        has = n > 0
        if has.any():
            per_pair = F.softplus(p[:, None, :] - p[:, :, None]) * safer   # softplus(p_j - p_i)
            loss = loss + (per_pair.sum(dim=(1, 2))[has] / n[has]).mean()
    return loss


def pairwise_accuracy(predicted: torch.Tensor, labels: torch.Tensor) -> float:
    """Among pairs (i, j) of one sample [N, K] with labels[i] > labels[j], the share with predicted[i] > predicted[j]
    (ties count half), as in scripts/diagnose_verifier.py; NaN if there is no such pair."""
    label_gt = (labels[:, :, None] - labels[:, None, :]) > TIE_TOLERANCE
    diff = predicted[:, :, None] - predicted[:, None, :]
    correct = (diff > 0).float() + 0.5 * (diff == 0).float()
    n = label_gt.sum().item()
    return float((correct * label_gt).sum().item() / n) if n else float("nan")


@torch.no_grad()
def evaluate(model: Verifier, loader: DataLoader, labels: str, device: str, analytic: bool = False,
             corner_weight: float = 0.0, margin_weight: float = 0.0, progress_mode: str = "pdm",
             step: bool = False, step_metrics=(), step_pos_weight=(1.0,) * len(ANY_STEP)) -> Dict[str, float]:
    """Regret and top-1 against the training target of --progress-mode (pdm: the labels; ep_cv: the CLS-style score).
    "pdm" picks by PDM+SL's own labels with its own progress definition, scored against that target.
    Also pair accuracy of the collision and TTC predictions within samples whose candidates' labels differ ("mixed"),
    and with step: the per-step loss and per-step AUROC / AP of each failure metric (matched replays only)."""
    model.eval()
    true, predicted, pdm, drivable_pred, drivable_label = [], [], [], [], []
    pair_pred = {COLLISION: [], TTC: []}
    pair_label = {COLLISION: [], TTC: []}
    step_scores = {name: [] for name in FAILURE_STEP_METRICS}
    step_labels = {name: [] for name in FAILURE_STEP_METRICS}
    step_losses = []
    step_hits = step_n = cand_hits = cand_n = 0
    analytic_losses = []
    for batch in loader:
        batch = to_device(batch, device)
        out, aux = model(batch["inputs"], batch["candidates"], return_aux=True)
        if out.shape[-1] == 1:
            target, gate = batch[f"metrics_{labels}"], None
            predicted.append(out[..., 0].cpu())
        else:
            out, target, gate = apply_progress_mode(out, batch, labels, progress_mode)
            g = 1.0 if gate is None else gate
            predicted.append((combined_score(torch.sigmoid(out)) * g).cpu())
        true.append((combined_score(target) * (1.0 if gate is None else gate)).cpu())
        pdm.append(combined_score(batch["metrics_cv"]).cpu())
        if out.shape[-1] > 1:
            drivable_pred.append(torch.sigmoid(out[..., DRIVABLE]).cpu())
            drivable_label.append(target[..., DRIVABLE].cpu())
            for c in pair_pred:
                pair_pred[c].append(out[..., c].cpu())
                pair_label[c].append(target[..., c].cpu())
        if step:
            targets = step_targets(batch)
            step_losses.append(step_loss(aux, targets, step_metrics, step_pos_weight).item())
            matched = batch["match"].bool()
            for c, name in enumerate(FAILURE_STEP_METRICS):
                step_scores[name].append(aux["step_logits"][matched][..., c].flatten().cpu())
                step_labels[name].append((targets["target"][matched][..., c] > 0).flatten().cpu())
        if analytic:
            targets = analytic_targets(batch)
            v = targets["valid"]
            analytic_losses.append(analytic_loss(aux, targets, corner_weight, margin_weight).item())
            step_logit = aux["step_logits"][v][..., DRIVABLE_STEP]
            step_hits += ((step_logit > 0).float() == targets["step_off"][v]).sum().item()
            step_n += step_logit.numel()
            cand_off = targets["step_off"][v].amax(dim=-1)
            cand_hits += ((out[v][..., DRIVABLE] < 0).float() == cand_off).sum().item()
            cand_n += cand_off.numel()
    true, predicted, pdm = torch.cat(true), torch.cat(predicted), torch.cat(pdm)
    extra = {}
    if drivable_pred:
        extra["drivable/pair_acc"] = pairwise_accuracy(torch.cat(drivable_pred), torch.cat(drivable_label))
        for c, name in ((COLLISION, "collision"), (TTC, "ttc")):
            pred, label = torch.cat(pair_pred[c]), torch.cat(pair_label[c])
            mixed = (label.max(dim=1).values - label.min(dim=1).values) > TIE_TOLERANCE
            extra[f"{name}/n_mixed"] = int(mixed.sum())
            extra[f"{name}/pair_acc_mixed"] = pairwise_accuracy(pred[mixed], label[mixed]) if mixed.any() \
                else float("nan")
    if step:
        extra["step/loss"] = float(np.mean(step_losses))
        for name in FAILURE_STEP_METRICS:
            auroc, ap = auroc_ap(torch.cat(step_scores[name]), torch.cat(step_labels[name]))
            extra[f"step/{name}/auroc"], extra[f"step/{name}/ap"] = auroc, ap
    if analytic:
        extra.update({"analytic/loss": float(np.mean(analytic_losses)), "analytic/step_acc": step_hits / step_n,
                      "analytic/candidate_acc": cand_hits / cand_n})

    informative = (true.max(dim=1).values - true.min(dim=1).values) > TIE_TOLERANCE
    out = {"n": len(true), "informative": informative.float().mean().item(), **extra}
    picks = {"verifier": first_max(predicted), "first": torch.zeros(len(true), dtype=torch.long), "pdm": first_max(pdm)}
    for subset, rows in [("all", slice(None)), ("informative", informative)]:
        if subset == "informative" and not informative.any():
            continue
        for name, pick in picks.items():
            for k, v in selection_metrics(true[rows], pick[rows]).items():
                out[f"{subset}/{name}/{k}"] = v
        for k, v in random_metrics(true[rows]).items():
            out[f"{subset}/random/{k}"] = v
    return out


def run(args, config=None) -> Dict[str, float]:
    """Trains and returns the best validation metrics. config: a DP config to build the verifier from (tests)."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = find_samples(args.data)
    assert files, f"no label samples under {args.data}"
    if args.overfit:
        # Sanity check: train and evaluate on the same few samples
        train_files = val_files = files[:args.overfit]
    else:
        split_seed = args.seed if args.split_seed is None else args.split_seed
        train_files, val_files = split_by_scenario(files, args.val_frac, split_seed)
        if args.train_frac < 1.0:
            # Learning curve: fewer training scenarios, same validation scenarios
            train_files = subsample_scenarios(train_files, args.train_frac, args.seed)
    step = args.step_weight > 0
    if args.progress_mode == "ep_cv":
        assert args.sidecar, "--progress-mode ep_cv needs --sidecar (scripts/make_epcv_sidecar.py)"
        assert args.objective == "metrics", "--progress-mode ep_cv needs --objective metrics"
    if step:
        assert args.sidecar, "--step-weight needs --sidecar with a scripts/make_step_sidecar.py dir"
        assert args.arch == "timestep", "--step-weight needs --arch timestep"
        assert not (args.analytic_weight > 0 or args.analytic_only) or "drivable" not in args.step_metrics, \
            "the analytic loss and --step-metrics drivable both train the drivable-area step logit; pick one"
        assert len(args.step_pos_weight) == len(FAILURE_STEP_METRICS), \
            f"--step-pos-weight needs {len(FAILURE_STEP_METRICS)} values ({', '.join(FAILURE_STEP_METRICS)})"
    sidecars = [Path(s).expanduser() for s in args.sidecar] if (args.progress_mode == "ep_cv" or step) else []
    if sidecars:
        has = lambda f: all((side / f.parent.name / f.name).exists() for side in sidecars)
        n_train, n_val = len(train_files), len(val_files)
        train_files, val_files = [f for f in train_files if has(f)], [f for f in val_files if has(f)]
        print(f"[train] sidecars found for {len(train_files)} / {n_train} train, {len(val_files)} / {n_val} val")
    print(f"[train] {len(train_files)} train / {len(val_files)} val samples, "
          f"{len({f.parent for f in train_files})} / {len({f.parent for f in val_files})} scenarios")

    assert args.arch == "plan" or args.objective == "metrics", "--arch timestep needs --objective metrics"
    assert args.step_heads == "shared" or args.arch == "timestep", "--step-heads grouped needs --arch timestep"
    assert args.pair_weight == 0 or args.objective == "metrics", "--pair-weight needs --objective metrics"
    analytic = args.analytic_only or args.analytic_weight > 0
    init = torch.load(args.init_from, map_location="cpu", weights_only=False) if args.init_from else None
    assert not analytic or args.arch == "timestep", "dense analytic labels need --arch timestep"
    assert args.step_lane == "none" or args.arch == "timestep", "--step-lane needs --arch timestep"
    assert analytic or (args.corner_weight == 0 and args.margin_weight == 0), \
        "--corner-weight / --margin-weight need --analytic-weight or --analytic-only"
    hparams = dict(depth=args.depth, num_heads=args.num_heads, dropout=0.0 if args.overfit else args.dropout,
                   use_scene=not args.no_scene, num_outputs=1 if args.objective == "classify" else len(METRICS),
                   arch=args.arch, geom_head=(analytic and (args.corner_weight > 0 or args.margin_weight > 0))
                   or bool(init and init["hparams"].get("geom_head")),
                   step_lane=args.step_lane, agg_tau=args.agg_tau, speed_skip_current=args.speed_skip_current,
                   step_heads=args.step_heads)
    if config is None:
        model = Verifier.from_dp_checkpoint(args.dp_args, args.dp_ckpt, device=args.device, **hparams)
    else:
        model = Verifier(config, **hparams).to(args.device)
    if init is not None:
        # Fine-tuning: every weight from a previous run (e.g. --analytic-only pretraining). Its geom_head is kept
        # (unused without --analytic-weight) so the state dicts match
        model.load_state_dict(init["state_dict"])
        print(f"[train] initialized from {args.init_from} (epoch {init.get('epoch')})")

    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         pin_memory=args.device.startswith("cuda"))
    train_loader = DataLoader(LabelDataset(train_files, sidecars), shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(LabelDataset(val_files, sidecars), shuffle=False, **loader_kwargs)

    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[train] trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f} M")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)

    best, best_pair, log = None, None, open(out / "log.jsonl", "a")
    for epoch in range(args.epochs):
        model.train()
        start, losses = time.time(), []
        for batch in train_loader:
            batch = to_device(batch, args.device)
            logits, aux = model(batch["inputs"], batch["candidates"], return_aux=True)
            if args.analytic_only:
                loss = analytic_loss(aux, analytic_targets(batch), args.corner_weight, args.margin_weight)
            elif args.objective == "classify":
                loss = classify_loss(logits[..., 0], batch[f"metrics_{args.labels}"], args.rank_temperature)
            else:
                lg, target, gate = apply_progress_mode(logits, batch, args.labels, args.progress_mode)
                loss = loss_fn(lg, target, args.rank_weight, args.rank_temperature, gate)
                if args.pair_weight > 0:
                    loss = loss + args.pair_weight * pair_loss(lg, target, args.pair_metrics)
            if "progress_raw" in aux and args.progress_weight > 0 and not args.analytic_only:
                loss = loss + args.progress_weight * F.smooth_l1_loss(
                    aux["progress_raw"] / PROGRESS_SCALE, batch[f"progress_{args.labels}"] / PROGRESS_SCALE)
            if args.analytic_weight > 0 and not args.analytic_only:
                loss = loss + args.analytic_weight * analytic_loss(aux, analytic_targets(batch), args.corner_weight,
                                                                   args.margin_weight)
            if step and not args.analytic_only:
                loss = loss + args.step_weight * step_loss(aux, step_targets(batch), args.step_metrics,
                                                           args.step_pos_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        metrics = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": time.time() - start,
                   **evaluate(model, val_loader, args.labels, args.device, analytic, args.corner_weight,
                              args.margin_weight, args.progress_mode, step, args.step_metrics,
                              args.step_pos_weight)}
        log.write(json.dumps(metrics) + "\n")
        log.flush()
        print(f"[epoch {epoch:3d}] loss {metrics['loss']:.4f} | regret verifier {metrics['all/verifier/regret']:.4f} "
              f"pdm {metrics['all/pdm/regret']:.4f} first {metrics['all/first/regret']:.4f} "
              f"random {metrics['all/random/regret']:.4f} | top1 verifier {metrics['all/verifier/top1']:.3f} "
              f"pdm {metrics['all/pdm/top1']:.3f} first {metrics['all/first/top1']:.3f}"
              + (f" | drivable pair acc {metrics['drivable/pair_acc']:.3f}" if "drivable/pair_acc" in metrics else "")
              + (f" | mixed pair acc collision {metrics['collision/pair_acc_mixed']:.3f}"
                 f" ttc {metrics['ttc/pair_acc_mixed']:.3f}" if "collision/pair_acc_mixed" in metrics else "")
              + (f" | step loss {metrics['step/loss']:.4f} auroc " + " ".join(
                  f"{n} {metrics[f'step/{n}/auroc']:.3f}" for n in FAILURE_STEP_METRICS) if step else "")
              + (f" | analytic loss {metrics['analytic/loss']:.4f} step acc {metrics['analytic/step_acc']:.4f}"
                 f" cand acc {metrics['analytic/candidate_acc']:.4f}" if analytic else ""))

        # Pretraining keeps the checkpoint with the lowest analytic loss; everything else the lowest regret
        key = "analytic/loss" if args.analytic_only else "all/verifier/regret"
        if best is None or metrics[key] < best[key]:
            best = metrics
            model.save(out / "best.pt", epoch=epoch, labels=args.labels, val_metrics=metrics)
        # Also the epoch with the best collision + TTC pair accuracy on mixed samples (best_pair.pt): in the per-step
        # screen it never coincided with the lowest-regret epoch
        pair = pair_score(metrics)
        if not args.analytic_only and np.isfinite(pair) and (best_pair is None or pair > pair_score(best_pair)):
            best_pair = metrics
            model.save(out / "best_pair.pt", epoch=epoch, labels=args.labels, val_metrics=metrics)
    model.save(out / "last.pt", epoch=args.epochs - 1, labels=args.labels)
    log.close()
    (out / "best_metrics.json").write_text(json.dumps(best, indent=2))
    if best_pair is not None:
        (out / "best_pair_metrics.json").write_text(json.dumps(best_pair, indent=2))
    print(f"[train] best epoch {best['epoch']}: regret {best['all/verifier/regret']:.4f}, wrote {out}")
    return best


def pair_score(metrics: Dict[str, float]) -> float:
    """Collision + TTC pair accuracy on mixed samples (NaN if either is missing), the best_pair.pt criterion."""
    return metrics.get("collision/pair_acc_mixed", float("nan")) + metrics.get("ttc/pair_acc_mixed", float("nan"))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="label dir (one subdirectory per scenario)")
    ap.add_argument("--out", default="runs/verifier")
    ap.add_argument("--dp-args", default=str(ROOT / "checkpoints" / "args.json"))
    ap.add_argument("--dp-ckpt", default=str(ROOT / "checkpoints" / "model.pth"))
    ap.add_argument("--labels", choices=["oracle", "cv"], default="oracle", help="training target")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--num-heads", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-scene", action="store_true", help="trajectory-only verifier (ablation 3.3)")
    ap.add_argument("--arch", choices=ARCHS, default="plan",
                    help="plan: one token per candidate; timestep: one token per scored state (see model.py)")
    ap.add_argument("--progress-weight", type=float, default=1.0,
                    help="timestep arch: weight of the smooth-L1 loss on raw progress")
    ap.add_argument("--rank-weight", type=float, default=3.0, help="weight of the listwise ranking loss")
    ap.add_argument("--rank-temperature", type=float, default=0.02,
                    help="softmax temperature of the target combined scores (ranking loss and classifier)")
    ap.add_argument("--objective", choices=["metrics", "classify"], default="metrics",
                    help="metrics: 7 metric logits, BCE + ranking loss; classify: one score per candidate, "
                         "cross-entropy against the best candidate (see classify_loss)")
    ap.add_argument("--analytic-weight", type=float, default=0.0,
                    help="timestep arch: weight of the dense analytic drivable-area loss added to the PDM-label loss")
    ap.add_argument("--analytic-only", action="store_true",
                    help="timestep arch: train on the dense analytic labels alone (pretraining; best = lowest analytic loss)")
    ap.add_argument("--corner-weight", type=float, default=0.0,
                    help="analytic loss: weight of the per-corner off-lane BCE (adds geom_head; 0 = off)")
    ap.add_argument("--margin-weight", type=float, default=0.0,
                    help="analytic loss: weight of the overshoot regression [m] (adds geom_head; 0 = off)")
    ap.add_argument("--step-lane", choices=STEP_LANE_MODES, default="none",
                    help="timestep arch: per-step local lane features added to each state's token (lane_features.py): "
                         "none (w6), scalars (exact geometry), segments (scalars + pooled nearest lane segments), "
                         "raster (scalars with the corner and route distances read from per-scene rasters)")
    ap.add_argument("--init-from", default=None,
                    help="checkpoint (train.py best.pt / last.pt) to start from, e.g. an --analytic-only run")
    ap.add_argument("--progress-mode", choices=["pdm", "ep_cv"], default="pdm",
                    help="progress term of the target and the score: pdm = PDM's (normalized by the best candidate); "
                         "ep_cv = CLS-style against the ego's constant-velocity progress, on computed route progress "
                         "(needs --sidecar; set --progress-weight 0, the learned progress head is not used)")
    ap.add_argument("--sidecar", nargs="+", default=None,
                    help="sidecar dirs in the labels' layout: scripts/make_epcv_sidecar.py (--progress-mode ep_cv) "
                         "and/or scripts/make_step_sidecar.py (--step-weight); samples missing from any are dropped")
    ap.add_argument("--step-weight", type=float, default=0.0,
                    help="timestep arch: weight of the per-step PDM-label loss (needs a step sidecar; 0 = off)")
    ap.add_argument("--step-metrics", nargs="+", choices=STEP_METRICS, default=STEP_METRICS,
                    help="per-step labels the step loss uses")
    ap.add_argument("--step-pos-weight", nargs="+", type=float, default=[1.0] * len(FAILURE_STEP_METRICS),
                    help="BCE pos_weight on failing steps, one per " + ", ".join(FAILURE_STEP_METRICS)
                         + " (scripts/per_step_stats.py suggests values)")
    ap.add_argument("--step-heads", choices=STEP_HEAD_MODES, default="shared",
                    help="timestep arch: one Linear for the five per-step outputs (shared), or an agent MLP for "
                         "collision and TTC plus a road MLP for drivable area, direction and speed limit (grouped)")
    ap.add_argument("--pair-weight", type=float, default=0.0,
                    help="weight of the within-scene pairwise loss on --pair-metrics (0 = off): every safer "
                         "candidate's pass logit above every less safe one's in the same sample")
    ap.add_argument("--pair-metrics", nargs="+", choices=sorted(PAIR_METRICS), default=["collision"],
                    help="metrics of the pairwise loss (--pair-weight)")
    ap.add_argument("--agg-tau", type=float, default=1.0,
                    help="timestep arch: temperature of the smooth max over steps (1 = logsumexp, as S1 / S1-EP); "
                         "about 0.2 with --step-weight")
    ap.add_argument("--speed-skip-current", action="store_true",
                    help="timestep arch: the speed-limit metric averages steps 1..40 only, as its label does")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed of the train/val split (default: --seed); fix it to compare runs on one val set")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="learning curve: train on this fraction of the training scenarios (subset chosen by --seed)")
    ap.add_argument("--overfit", type=int, default=0, help="train and evaluate on the first N samples")
    ap.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
