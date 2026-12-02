from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional
import warnings

import torch

if TYPE_CHECKING:
    import numpy as np
    from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput


@dataclass
class SelectionContext:
    """
    Everything a selector may look at besides the candidates. Selectors read only what they need.

        inputs:         normalized model inputs, each [B, ...] (learned selector)
        planner_input:  nuPlan PlannerInput of the current step (PDM / oracle selectors)
        scenario:       the nuPlan scenario, i.e. the logged future (oracle selector only)
        noise_scale:    initial-noise std of each of the K candidates (recorded with the labels)
        encoding:       sampler's scene encoding [B, N, D], for these same normalized inputs
    """
    inputs: Optional[Dict[str, torch.Tensor]] = None
    planner_input: Optional["PlannerInput"] = None
    scenario: Optional["AbstractScenario"] = None
    noise_scale: Optional[List[float]] = None
    encoding: Optional[torch.Tensor] = None


class AbstractSelector(ABC):
    """Picks one of K trajectory candidates per scene."""

    def initialize(self, initialization: "PlannerInitialization") -> None:
        """Called once per scenario, from the planner's initialize (map, route, ...)."""
        pass

    def configure_sampler_encoder(self, encoder: torch.nn.Module) -> None:
        """Called after loading the sampler; learned selectors check whether its encoding can be reused."""
        pass

    def prepare(self, candidates: torch.Tensor, context: SelectionContext) -> None:
        """Called once per scenario with the first step's inputs, before the timed select (e.g. CUDA graph capture)."""
        pass

    @abstractmethod
    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        """
        Args:
            candidates: [B, K, P, T, 4] unnormalized future states from sample_candidates
            context: SelectionContext of the current step

        Returns:
            indices: [B] long, the chosen candidate per scene
        """
        raise NotImplementedError


class FirstSample(AbstractSelector):
    """Always candidate 0. With the same seed this is the vanilla planner."""

    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        return torch.zeros(candidates.shape[0], dtype=torch.long, device=candidates.device)


class Random(AbstractSelector):
    """Uniformly random candidate, from its own generator so it does not shift the sampler's noise."""

    def __init__(self, seed: int = 0):
        self._seed = seed
        self._generator = torch.Generator().manual_seed(seed)
        #self._generator = None

    def initialize(self, initialization: "PlannerInitialization") -> None:
        #self._generator = None
        # Reseed per scenario so results do not depend on which scenarios a worker ran before
        self._generator.manual_seed(self._seed)

    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        # if self._generator is None:
        #     self._generator = torch.Generator().manual_seed(self._seed)
            
        B, K = candidates.shape[:2]
        return torch.randint(0, K, (B,), generator=self._generator).to(candidates.device)

    def __getstate__(self):
        state = self.__dict__.copy()
        generator = state.pop("_generator")
        state["_generator_state"] = generator.get_state()
        return state

    def __setstate__(self, state):
        state = state.copy()
        generator_state = state.pop("_generator_state")
        self.__dict__.update(state)
        self._generator = torch.Generator()
        self._generator.set_state(generator_state)


class PDMSelector(AbstractSelector):
    """
    Baseline (2): PDM-Closed's scorer over the K DP candidates, with constant-velocity forecasts of the other agents.
    Scores the first 4 s of each ego plan after LQR tracking; ties (including all-zero) go to the lowest index,
    so it falls back to candidate 0 (vanilla DP) when it cannot tell candidates apart. No emergency brake.
    """

    def __init__(self, map_radius: float = 50.0, proposal_poses: int = 40):
        # Lazy import: nuplan / tuplan_garage are only needed when this selector is used
        from diffusion_planner.scorer.pdm_scoring import PDMCandidateScorer

        self._scorer = PDMCandidateScorer(map_radius=map_radius, proposal_poses=proposal_poses)
        self.last_scores = None

    def initialize(self, initialization: "PlannerInitialization") -> None:
        self._scorer.initialize(initialization)

    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        assert candidates.shape[0] == 1, "PDMSelector scores one scene (closed-loop simulation)"
        assert context.planner_input is not None, "PDMSelector needs the PlannerInput"

        ego_plans = candidates[0, :, 0].detach().cpu().numpy().astype("float64") # [K, T, 4]
        self.last_scores = self._score(context.planner_input, ego_plans)         # [K]

        # np.argmax returns the first maximum, i.e. the lowest index on ties
        return torch.tensor([int(self.last_scores.argmax())], dtype=torch.long, device=candidates.device)

    def _score(self, planner_input: "PlannerInput", ego_plans) -> "np.ndarray":
        """[K] score of each ego plan ([K, T, 4] float64), higher is better."""
        return self._scorer.score(planner_input, ego_plans)

    def last_metrics(self):
        """Per-metric PDM scores of the last select() call, see PDMCandidateScorer.last_metrics."""
        return self._scorer.last_metrics()


class PDMSpeedLimitSelector(PDMSelector):
    """
    PDMSelector plus nuPlan's speed-limit metric, which PDM's score leaves out: the weighted metrics are combined with
    the closed-loop score's weights (progress 5, TTC 5, speed limit 4, comfort 2) instead of PDM's (5, 5, 2). Week 1's
    PDM-selected runs lost 2-3 points of speed-limit compliance (task 2.15).
    """

    def _score(self, planner_input: "PlannerInput", ego_plans) -> "np.ndarray":
        from diffusion_planner.scorer.metrics import combined_score, from_pdm

        self._scorer.score(planner_input, ego_plans)
        return combined_score(from_pdm(self._scorer.last_metrics(), self._scorer.speed_limit_compliance()))


class PDMExpertProgressSelector(PDMSelector):
    """
    PDMSpeedLimitSelector's constant-velocity metrics with nuPlan's progress definition: each candidate's progress
    relative to the human driver's logged progress over the same horizon, plus ego_is_making_progress as a
    multiplicative metric (combined_score_expert). The other agents keep their constant-velocity forecasts, so this
    is OracleExpertProgressSelector without logged agent futures: the score a selector would reach with a perfect
    prediction of the human driver's progress. Non-reactive simulation only (the human's progress is read from the
    log).
    """

    def __init__(self, map_radius: float = 50.0, proposal_poses: int = 40):
        super().__init__(map_radius=map_radius, proposal_poses=proposal_poses)
        self._scenario = None

    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        assert context.scenario is not None, "PDMExpertProgressSelector needs the scenario (logged human progress)"
        self._scenario = context.scenario
        return super().select(candidates, context)

    def _score(self, planner_input: "PlannerInput", ego_plans) -> "np.ndarray":
        from diffusion_planner.scorer.metrics import combined_score_expert, from_pdm

        self._scorer.score(planner_input, ego_plans)
        metrics = from_pdm(self._scorer.last_metrics(), self._scorer.speed_limit_compliance())
        progress = self._scorer.last_metrics()["progress_raw"]
        expert = self._scorer.expert_progress(self._scenario, planner_input.iteration.index)
        return combined_score_expert(metrics, progress, expert)


class PDMEstimatedProgressSelector(PDMSelector):
    """
    PDMExpertProgressSelector with the human driver's progress estimated instead of read from the log, so it can
    run at test time. Training-free estimates of the human's progress over the scored horizon:

        median  median raw progress of the K candidates (DP imitates human drivers)
        first   raw progress of candidate 0; with NOISE=0.5,1.5 that is vanilla DP's own plan
        cv      constant velocity: ego's current longitudinal speed x horizon
        ca      constant acceleration: v t + a t^2 / 2, or the stopping distance v^2 / (2 |a|) if ego stops sooner

    Works in reactive simulation too (nothing is read from the log).
    """

    ESTIMATES = ("median", "first", "cv", "ca")

    def __init__(self, estimate: str = "median", map_radius: float = 50.0, proposal_poses: int = 40):
        super().__init__(map_radius=map_radius, proposal_poses=proposal_poses)
        assert estimate in self.ESTIMATES, f"estimate must be one of {self.ESTIMATES}, got {estimate}"
        self._estimate = estimate
        self.last_estimate = None

    def _score(self, planner_input: "PlannerInput", ego_plans) -> "np.ndarray":
        from diffusion_planner.scorer.metrics import combined_score_expert, from_pdm

        self._scorer.score(planner_input, ego_plans)
        metrics = from_pdm(self._scorer.last_metrics(), self._scorer.speed_limit_compliance())
        progress = self._scorer.last_metrics()["progress_raw"]
        self.last_estimate = self.estimate_progress(planner_input, progress)
        return combined_score_expert(metrics, progress, self.last_estimate)

    def estimate_progress(self, planner_input: "PlannerInput", progress) -> float:
        """Estimated progress [m] of the human driver over the scored horizon."""
        import numpy as np

        if self._estimate == "median":
            return float(np.median(progress))
        if self._estimate == "first":
            return float(progress[0])
        horizon_s = self._scorer.horizon_poses * self._scorer._proposal_sampling.interval_length
        car = planner_input.history.current_state[0].dynamic_car_state
        v, a = max(float(car.rear_axle_velocity_2d.x), 0.0), float(car.rear_axle_acceleration_2d.x)
        if self._estimate == "cv" or a >= 0.0:
            return v * horizon_s + (0.5 * a * horizon_s ** 2 if self._estimate == "ca" else 0.0)
        stop_s = v / -a
        return v * v / (2.0 * -a) if stop_s < horizon_s else v * horizon_s + 0.5 * a * horizon_s ** 2


class OracleSelector(PDMSelector):
    """
    Upper bound for the headroom run: PDMSelector, but the other agents follow their logged futures instead of
    constant-velocity forecasts. Non-reactive simulation only (in reactive simulation agents leave the log).
    """

    def __init__(self, map_radius: float = 50.0, proposal_poses: int = 40):
        from diffusion_planner.scorer.pdm_scoring import PDMOracleCandidateScorer

        self._scorer = PDMOracleCandidateScorer(map_radius=map_radius, proposal_poses=proposal_poses)
        self.last_scores = None

    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        assert context.scenario is not None, "OracleSelector needs the scenario (logged future)"
        self._scorer.scenario = context.scenario
        return super().select(candidates, context)


class OracleSpeedLimitSelector(OracleSelector):
    """
    OracleSelector with PDMSpeedLimitSelector's combined score (CLS weights, speed limit included), i.e. the argmax
    of the verifier's current training target (metrics_oracle of the label files). OracleSelector itself uses PDM's
    own score, without speed limit. Non-reactive simulation only.
    """

    def _score(self, planner_input: "PlannerInput", ego_plans) -> "np.ndarray":
        from diffusion_planner.scorer.metrics import combined_score, from_pdm

        self._scorer.score(planner_input, ego_plans)
        return combined_score(from_pdm(self._scorer.last_metrics(), self._scorer.speed_limit_compliance()))


class OracleExpertProgressSelector(OracleSelector):
    """
    OracleSpeedLimitSelector with nuPlan's progress definition instead of PDM's: each candidate's progress relative
    to the human driver's logged progress over the same horizon, plus ego_is_making_progress as a multiplicative
    metric (diffusion_planner.scorer.metrics.combined_score_expert). Tests whether this label definition tracks the
    closed-loop score better than the current one. Non-reactive simulation only.

    stats_dir: if set, one CSV per scenario with, per step, the pick under both definitions and the progress values.
    """

    def __init__(self, map_radius: float = 50.0, proposal_poses: int = 40, stats_dir: Optional[str] = None):
        super().__init__(map_radius=map_radius, proposal_poses=proposal_poses)
        self._stats_dir = stats_dir
        self._scenario = None

    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        self._scenario = context.scenario
        return super().select(candidates, context)

    def _score(self, planner_input: "PlannerInput", ego_plans) -> "np.ndarray":
        import numpy as np
        from diffusion_planner.scorer.metrics import combined_score, combined_score_expert, from_pdm

        self._scorer.score(planner_input, ego_plans)
        metrics = from_pdm(self._scorer.last_metrics(), self._scorer.speed_limit_compliance())
        progress = self._scorer.last_metrics()["progress_raw"]
        expert = self._scorer.expert_progress(self._scenario, planner_input.iteration.index)
        scores = combined_score_expert(metrics, progress, expert)

        if self._stats_dir is not None:
            old = combined_score(metrics)
            self._write_stats(planner_input.iteration.index, int(np.argmax(old)), int(np.argmax(scores)),
                              expert, progress)
        return scores

    def _write_stats(self, iteration: int, old_pick: int, new_pick: int, expert: float, progress) -> None:
        import os
        scenario = self._scenario
        path = os.path.join(self._stats_dir, f"{scenario.log_name}__{scenario.token}__{scenario.scenario_type}.csv")
        new_file = not os.path.exists(path)
        os.makedirs(self._stats_dir, exist_ok=True)
        with open(path, "a") as f:
            if new_file:
                f.write("iteration,old_pick,new_pick,expert_progress,max_progress,min_progress\n")
            f.write(f"{iteration},{old_pick},{new_pick},{expert:.3f},{max(progress):.3f},{min(progress):.3f}\n")


def gather_selected(candidates: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    Args:
        candidates: [B, K, P, T, 4]
        indices: [B]

    Returns:
        selected: [B, P, T, 4], same layout as model(inputs)[1]["prediction"]
    """
    return candidates[torch.arange(candidates.shape[0], device=candidates.device), indices]


class VerifierSelector(AbstractSelector):
    """
    Learned verifier (diffusion_planner.scorer.model.Verifier): the candidate with the highest predicted combined
    score; ties go to the lowest index, as in PDMSelector. Loads the checkpoint once.
    """

    def __init__(self, ckpt_path: str, args_file: str, device: str = "cuda", reuse_encoding: bool = True,
                 prune_lanes: bool = False, cuda_graph: bool = False):
        from diffusion_planner.scorer.model import Verifier

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self._device = device
        self._model = Verifier.load(ckpt_path, args_file, device=device)
        if prune_lanes and self._model.step_lane != "scalars":
            raise ValueError("Lane pruning needs a verifier with step_lane=scalars")
        self._model.prune_lanes = prune_lanes
        self._reuse_encoding = reuse_encoding
        self._encoding_verified = False
        self._encoding_mismatch = False
        # Speed experiment 4: replay the timestep network as a CUDA graph (captured in prepare, outside the timing)
        self._cuda_graph = cuda_graph and device.startswith("cuda")
        if self._cuda_graph and (self._model.arch != "timestep" or self._model.step_lane != "scalars"):
            raise ValueError("CUDA graph replay needs a verifier with arch=timestep and step_lane=scalars")
        self.preparation: Optional[Dict] = None

    def configure_sampler_encoder(self, encoder: torch.nn.Module) -> None:
        """Check weights and buffers once at initialization, outside the per-step timing. If the sampler's encoder
        does not match the verifier's, warn and fall back to the verifier's own encoder for this scenario."""
        self._encoding_verified = False
        self._encoding_mismatch = False
        if not self._reuse_encoding or not self._model.use_scene:
            return
        mismatch = self._encoder_mismatch(encoder)
        if mismatch is not None:
            warnings.warn(f"{mismatch}; encoding reuse disabled, the verifier runs its own encoder")
            self._encoding_mismatch = True
            return
        self._encoding_verified = True

    def _encoder_mismatch(self, encoder: torch.nn.Module) -> Optional[str]:
        if encoder.training or self._model.encoder.training:
            return "Encoding reuse requires both encoders in eval mode"
        sampler_state = encoder.state_dict()
        verifier_state = self._model.encoder.state_dict()
        if sampler_state.keys() != verifier_state.keys():
            return "Sampler and verifier encoder state keys differ"
        for name, value in sampler_state.items():
            other = verifier_state[name]
            if value.dtype != other.dtype or not torch.equal(value.detach().cpu(), other.detach().cpu()):
                return f"Sampler and verifier encoder differ at {name}"
        return None

    @torch.no_grad()
    def prepare(self, candidates: torch.Tensor, context: SelectionContext) -> None:
        """Capture the CUDA graph for this checkpoint and K (B = 1) from the first step's inputs."""
        from diffusion_planner.scorer.cuda_graph_verifier import CudaGraphTimestepNetwork
        from diffusion_planner.scorer.lane_features import step_lane_features
        from diffusion_planner.scorer.model import HORIZON

        if not self._cuda_graph or self._model.timestep_runner is not None:
            return
        inputs = {k: v.to(self._device) for k, v in context.inputs.items()}
        plans = candidates[:, :, 0].to(self._device).float()
        memory, mask = self._model.encode(inputs, self._context_encoding(context))
        scalars = step_lane_features(inputs, plans, HORIZON, prune=self._model.prune_lanes)["scalars"]
        runner = CudaGraphTimestepNetwork(self._model)
        self.preparation = runner.prepare(memory, mask, plans, scalars)
        self._model.timestep_runner = runner

    def _context_encoding(self, context: SelectionContext) -> Optional[torch.Tensor]:
        if context.encoding is None or not self._reuse_encoding or not self._model.use_scene or self._encoding_mismatch:
            return None
        if not self._encoding_verified:
            raise ValueError("Call configure_sampler_encoder before reusing its encoding")
        return context.encoding.to(self._device)

    @torch.no_grad()
    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        assert context.inputs is not None, "VerifierSelector needs the normalized model inputs"
        inputs = {k: v.to(self._device) for k, v in context.inputs.items()}
        scores = self._model.score(inputs, candidates[:, :, 0].to(self._device).float(),
                                   encoding=self._context_encoding(context))   # [B, K]
        best = scores.max(dim=1, keepdim=True).values
        return (scores >= best - 1e-6).float().argmax(dim=1).to(candidates.device)


class VerifierExpertProgressSelector(VerifierSelector):
    """
    VerifierSelector with progress scored against an estimate of the human driver's progress instead of PDM's
    normalization: progress = min(1, max(raw, 2 m) / max(E, 2 m)), no safety gating, and ego_is_making_progress as a
    multiplier (as in combined_score_expert). E = ego's current longitudinal speed x 4 s (constant velocity, as
    PDMEstimatedProgressSelector's "cv"). The other metrics are the verifier's predictions.

    raw_source: "predicted" = the verifier's own raw-progress head (any checkpoint, no retraining);
                "computed" = progress along the route from the plan (route_progress), as a model trained with
                --progress-mode ep_cv was trained on
    """

    def __init__(self, ckpt_path: str, args_file: str, device: str = "cuda", raw_source: str = "predicted",
                 reuse_encoding: bool = True, prune_lanes: bool = False, cuda_graph: bool = False):
        super().__init__(ckpt_path=ckpt_path, args_file=args_file, device=device, reuse_encoding=reuse_encoding,
                         prune_lanes=prune_lanes, cuda_graph=cuda_graph)
        assert raw_source in ("predicted", "computed"), f"raw_source must be predicted or computed, got {raw_source}"
        self._raw_source = raw_source
        self.last_estimate = None
        self.last_scores = None

    @torch.no_grad()
    def select(self, candidates: torch.Tensor, context: SelectionContext) -> torch.Tensor:
        from diffusion_planner.scorer.metrics import combined_score
        from diffusion_planner.scorer.route_progress import (constant_velocity_expert, expert_progress_score,
                                                             route_progress)

        assert context.inputs is not None and context.planner_input is not None, \
            "VerifierExpertProgressSelector needs the model inputs and the PlannerInput"
        inputs = {k: v.to(self._device) for k, v in context.inputs.items()}
        plans = candidates[:, :, 0].to(self._device).float()
        out, aux = self._model(inputs, plans, encoding=self._context_encoding(context), return_aux=True)
        probs = torch.sigmoid(out).clone()                                  # [B, K, 7]
        if self._raw_source == "predicted":
            raw = aux["progress_raw"]                                       # [B, K] metres
        else:
            rl, pl = context.inputs["route_lanes"].cpu().numpy(), candidates[:, :, 0].cpu().numpy()
            raw = torch.stack([torch.from_numpy(route_progress(rl[b], pl[b])).float() for b in range(len(pl))])
            raw = raw.to(probs.device)

        car = context.planner_input.history.current_state[0].dynamic_car_state
        speed = torch.full((probs.shape[0],), float(car.rear_axle_velocity_2d.x), device=probs.device)
        expert = constant_velocity_expert(speed)
        self.last_estimate = float(expert[0])
        ratio, making = expert_progress_score(raw, expert)
        probs[..., 3] = ratio
        scores = combined_score(probs) * making                             # [B, K]
        self.last_scores = scores[0].cpu().numpy()                          # scene 0, for recorders and probes
        best = scores.max(dim=1, keepdim=True).values
        return (scores >= best - 1e-6).float().argmax(dim=1).to(candidates.device)
