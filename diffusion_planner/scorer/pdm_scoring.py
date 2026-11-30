import copy
import warnings
from typing import Dict, List

import numpy as np
import numpy.typing as npt
import shapely.creation
from shapely.geometry import Point

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects import TrackedObject
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData
from nuplan.planning.metrics.utils.collision_utils import CollisionType
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.idm.utils import is_agent_ahead, is_agent_behind
from nuplan.planning.simulation.observation.observation_type import Observation
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import (
    get_drivable_area_map,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
from tuplan_garage.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
    STOPPED_SPEED_THRESHOLD,
    PDMScorer,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_utils import get_collision_type
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex,
    EgoAreaIndex,
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath

from diffusion_planner.scorer.metrics import oncoming_run_distance, overspeed, speed_limit_compliance


def relative_to_global_poses(ego_state: EgoState, predictions: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Ego-frame DP predictions to global rear-axle poses, as transform_predictions_to_states does.

    Args:
        ego_state: current ego state (DP's frame is its rear axle)
        predictions: [K, T, 4] ego-frame (x, y, cos, sin)

    Returns:
        poses: [K, T, 3] global (x, y, heading)
    """
    x0, y0, h0 = ego_state.rear_axle.serialize()
    cos0, sin0 = np.cos(h0), np.sin(h0)
    x, y = predictions[..., 0], predictions[..., 1]
    heading = np.arctan2(predictions[..., 3], predictions[..., 2]) + h0
    return np.stack([
        x0 + cos0 * x - sin0 * y,
        y0 + sin0 * x + cos0 * y,
        np.arctan2(np.sin(heading), np.cos(heading)),
    ], axis=-1)


class PerStepPDMScorer(PDMScorer):
    """
    PDMScorer that also keeps, per candidate and scored state, the events behind its collision and TTC metrics; PDM
    keeps only the first failing step (_collision_time_idcs, _ttc_time_idcs). Both methods are copies of tuplan's with
    the recording added; scores are unchanged. Per-step arrays [K, T], T = num_poses + 1 (the current state first):

        coll_fail   max over the at-fault events at the step of 1 - their score (1 agent, 0.5 static object), else 0
        contact     a not-at-fault contact at the step (the object is ignored from then on, as PDM does)
        ttc_fail    PDM's TTC check fails at the step
        ttc_offset  index into PDM's projections (0, 0.3, 0.6, 0.9 s) of the first that fails at the step, else 4
    and per candidate: coll_type, the first at-fault object's TrackedObjectType value (-1 none), and coll_xy, its
    current global centre (NaN none).
    """
    TTC_NONE = 4

    def _reset(self, states, *args, **kwargs) -> None:
        super()._reset(states, *args, **kwargs)
        K, T = states.shape[:2]
        self._coll_fail = np.zeros((K, T), dtype=np.float64)
        self._contact = np.zeros((K, T), dtype=np.bool_)
        self._ttc_fail = np.zeros((K, T), dtype=np.bool_)
        self._ttc_offset = np.full((K, T), self.TTC_NONE, dtype=np.int8)
        self._coll_type = np.full(K, -1, dtype=np.int8)
        self._coll_xy = np.full((K, 2), np.nan, dtype=np.float64)

    def _calculate_no_at_fault_collision(self) -> None:
        no_collision_scores = np.ones(self._num_proposals, dtype=np.float64)

        proposal_collided_track_ids = {
            proposal_idx: copy.deepcopy(self._observation.collided_track_ids)
            for proposal_idx in range(self._num_proposals)
        }

        for time_idx in range(self._proposal_sampling.num_poses + 1):
            ego_polygons = self._ego_polygons[:, time_idx]
            intersecting = self._observation[time_idx].query(ego_polygons, predicate="intersects")

            if len(intersecting) == 0:
                continue

            for proposal_idx, geometry_idx in zip(intersecting[0], intersecting[1]):
                token = self._observation[time_idx].tokens[geometry_idx]
                if (self._observation.red_light_token in token) or (token in proposal_collided_track_ids[proposal_idx]):
                    continue

                ego_in_multiple_lanes_or_nondrivable_area = (
                    self._ego_areas[proposal_idx, time_idx, EgoAreaIndex.MULTIPLE_LANES]
                    or self._ego_areas[proposal_idx, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA]
                )

                tracked_object = self._observation.unique_objects[token]

                # classify collision
                collision_type: CollisionType = get_collision_type(
                    self._states[proposal_idx, time_idx],
                    self._ego_polygons[proposal_idx, time_idx],
                    tracked_object,
                    self._observation[time_idx][token],
                )
                collisions_at_stopped_track_or_active_front: bool = collision_type in [
                    CollisionType.ACTIVE_FRONT_COLLISION,
                    CollisionType.STOPPED_TRACK_COLLISION,
                ]
                collision_at_lateral: bool = collision_type == CollisionType.ACTIVE_LATERAL_COLLISION

                # 1. at fault collision
                if collisions_at_stopped_track_or_active_front or (
                    ego_in_multiple_lanes_or_nondrivable_area and collision_at_lateral
                ):
                    no_at_fault_collision_score = (
                        0.0 if tracked_object.tracked_object_type in AGENT_TYPES else 0.5
                    )
                    no_collision_scores[proposal_idx] = np.minimum(
                        no_collision_scores[proposal_idx], no_at_fault_collision_score
                    )
                    self._collision_time_idcs[proposal_idx] = min(time_idx, self._collision_time_idcs[proposal_idx])
                    # Recording (not in tuplan)
                    self._coll_fail[proposal_idx, time_idx] = max(
                        self._coll_fail[proposal_idx, time_idx], 1.0 - no_at_fault_collision_score
                    )
                    if self._coll_type[proposal_idx] < 0:
                        self._coll_type[proposal_idx] = tracked_object.tracked_object_type.value
                        # Its current position (map 0), to match against DP's input agents, which hold current states
                        centroid = self._observation[0][token].centroid
                        self._coll_xy[proposal_idx] = (centroid.x, centroid.y)

                else:  # 2. no at fault collision
                    proposal_collided_track_ids[proposal_idx].append(token)
                    self._contact[proposal_idx, time_idx] = True  # recording (not in tuplan)

        self._multi_metrics[MultiMetricIndex.NO_COLLISION] = no_collision_scores

    def _calculate_ttc(self):
        ttc_scores = np.ones(self._num_proposals, dtype=np.float64)
        temp_collided_track_ids = {
            proposal_idx: copy.deepcopy(self._observation.collided_track_ids)
            for proposal_idx in range(self._num_proposals)
        }

        # calculate TTC for 1s in the future with less temporal resolution.
        future_time_idcs = np.arange(0, 10, 3)
        n_future_steps = len(future_time_idcs)

        # create polygons for each ego position and 1s future projection
        coords_exterior = self._ego_coords.copy()
        coords_exterior[:, :, BBCoordsIndex.CENTER, :] = coords_exterior[:, :, BBCoordsIndex.FRONT_LEFT, :]
        coords_exterior_time_steps = np.repeat(coords_exterior[:, :, None], n_future_steps, axis=2)

        speeds = np.hypot(
            self._states[..., StateIndex.VELOCITY_X],
            self._states[..., StateIndex.VELOCITY_Y],
        )

        dxy_per_s = np.stack(
            [
                np.cos(self._states[..., StateIndex.HEADING]) * speeds,
                np.sin(self._states[..., StateIndex.HEADING]) * speeds,
            ],
            axis=-1,
        )

        for idx, future_time_idx in enumerate(future_time_idcs):
            delta_t = float(future_time_idx) * self._proposal_sampling.interval_length
            coords_exterior_time_steps[:, :, idx] = (
                coords_exterior_time_steps[:, :, idx] + dxy_per_s[:, :, None] * delta_t
            )

        polygons = shapely.creation.polygons(coords_exterior_time_steps)

        # check collision for each proposal and projection
        for time_idx in range(self._proposal_sampling.num_poses + 1):
            for step_idx, future_time_idx in enumerate(future_time_idcs):
                current_time_idx = time_idx + future_time_idx
                polygons_at_time_step = polygons[:, time_idx, step_idx]
                intersecting = self._observation[current_time_idx].query(polygons_at_time_step, predicate="intersects")

                if len(intersecting) == 0:
                    continue

                for proposal_idx, geometry_idx in zip(intersecting[0], intersecting[1]):
                    token = self._observation[current_time_idx].tokens[geometry_idx]
                    if (
                        (self._observation.red_light_token in token)
                        or (token in temp_collided_track_ids[proposal_idx])
                        or (speeds[proposal_idx, time_idx] < STOPPED_SPEED_THRESHOLD)
                    ):
                        continue

                    ego_in_multiple_lanes_or_nondrivable_area = (
                        self._ego_areas[proposal_idx, time_idx, EgoAreaIndex.MULTIPLE_LANES]
                        or self._ego_areas[proposal_idx, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA]
                    )
                    ego_rear_axle: StateSE2 = StateSE2(*self._states[proposal_idx, time_idx, StateIndex.STATE_SE2])

                    centroid = self._observation[current_time_idx][token].centroid
                    track_heading = self._observation.unique_objects[token].box.center.heading
                    track_state = StateSE2(centroid.x, centroid.y, track_heading)
                    if is_agent_ahead(ego_rear_axle, track_state) or (
                        (
                            ego_in_multiple_lanes_or_nondrivable_area
                            or self._map_api.is_in_layer(ego_rear_axle, layer=SemanticMapLayer.INTERSECTION)
                        )
                        and not is_agent_behind(ego_rear_axle, track_state)
                    ):
                        ttc_scores[proposal_idx] = np.minimum(ttc_scores[proposal_idx], 0.0)
                        self._ttc_time_idcs[proposal_idx] = min(time_idx, self._ttc_time_idcs[proposal_idx])
                        # Recording (not in tuplan); step_idx rises in the inner loop, so the first hit is the lowest
                        self._ttc_fail[proposal_idx, time_idx] = True
                        self._ttc_offset[proposal_idx, time_idx] = min(
                            step_idx, self._ttc_offset[proposal_idx, time_idx]
                        )
                    else:
                        temp_collided_track_ids[proposal_idx].append(token)

        self._weighted_metrics[WeightedMetricIndex.TTC] = ttc_scores

    def per_step(self) -> Dict[str, np.ndarray]:
        """The recorded arrays of the last score_proposals call plus the per-step map areas (see the class docstring)."""
        centers = self._ego_coords[:, :, BBCoordsIndex.CENTER]
        oncoming = self._ego_areas[:, :, EgoAreaIndex.ONCOMING_TRAFFIC]
        return {
            "coll_fail": self._coll_fail.copy(),
            "contact": self._contact.copy(),
            "offroad": self._ego_areas[:, :, EgoAreaIndex.NON_DRIVABLE_AREA].copy(),
            "multiple_lanes": self._ego_areas[:, :, EgoAreaIndex.MULTIPLE_LANES].copy(),
            "oncoming": oncoming.copy(),
            "oncoming_run": oncoming_run_distance(centers, oncoming),
            "ttc_fail": self._ttc_fail.copy(),
            "ttc_offset": self._ttc_offset.copy(),
            "coll_type": self._coll_type.copy(),
            "coll_xy": self._coll_xy.copy(),
        }


class PDMCandidateScorer(PDMClosedPlanner):
    """
    PDM-Closed's map handling, constant-velocity forecasts, LQR simulation and scoring, applied to externally
    given proposals instead of PDM's own centerline proposals. Mirrors PDMClosedPlanner.compute_planner_trajectory
    and _get_closed_loop_trajectory with steps 3 (generate) and 6 (brake / extend) replaced.
    """

    def __init__(self, map_radius: float = 50.0, proposal_poses: int = 40, interval_length: float = 0.1,
                 per_step: bool = False):
        """per_step: score with PerStepPDMScorer (same scores, plus per_step()); off in closed loop by default."""
        # Same sampling as tuplan's pdm_closed_planner.yaml; PDM's proposal generator is never used
        super().__init__(
            trajectory_sampling=TrajectorySampling(num_poses=80, interval_length=interval_length),
            proposal_sampling=TrajectorySampling(num_poses=proposal_poses, interval_length=interval_length),
            idm_policies=None,
            lateral_offsets=None,
            map_radius=map_radius,
        )
        if per_step:
            self._scorer = PerStepPDMScorer(self._proposal_sampling)
        self._speed_limits: Dict[str, float] = {}

    @property
    def horizon_poses(self) -> int:
        return self._proposal_sampling.num_poses

    def initialize(self, initialization: PlannerInitialization) -> None:
        super().initialize(initialization)
        self._speed_limits: Dict[str, float] = {} # map object id -> speed limit [m/s] (NaN: none), per scenario

    def _update_observation(self, ego_state: EgoState, current_input: PlannerInput) -> None:
        """Constant-velocity forecasts of the current detections (overridden by the oracle)."""
        _, observation = current_input.history.current_state
        self._observation.update(ego_state, observation, current_input.traffic_light_data, self._route_lane_dict)

    def score(self, current_input: PlannerInput, predictions: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Args:
            current_input: planner input of the current step
            predictions: [K, T, 4] ego-frame DP plans (x, y, cos, sin) at 0.1 s, T >= horizon_poses

        Returns:
            scores: [K] PDM scores in [0, 1] of the first horizon_poses steps (after LQR tracking)
        """
        ego_state, _ = current_input.history.current_state

        # As in PDMClosedPlanner.compute_planner_trajectory
        if self._iteration == 0:
            self._route_roadblock_correction(ego_state)
        self._drivable_area_map = get_drivable_area_map(self._map_api, ego_state, self._map_radius)

        # 1. Environment forecast and observation update
        self._update_observation(ego_state, current_input)

        # 2. Centerline, built once per scenario like PDM's proposal paths (needed for progress)
        if self._iteration == 0:
            self._centerline = PDMPath(self._get_discrete_centerline(self._get_starting_lane(ego_state)))

        # 3. Candidates as PDM state arrays [K, 1 + horizon, StateIndex.size()]: current state, then the plan's
        #    poses. The LQR tracker only reads the poses of the proposals it follows.
        poses = relative_to_global_poses(ego_state, predictions[:, :self.horizon_poses])
        states = np.zeros((len(poses), self.horizon_poses + 1, StateIndex.size()), dtype=np.float64)
        states[:, 0] = ego_state_to_state_array(ego_state)
        states[:, 1:, StateIndex.STATE_SE2] = poses

        # 4. Simulate, 5. score
        simulated_states = self._simulator.simulate_proposals(states, ego_state)
        scores = self._scorer.score_proposals(
            simulated_states,
            ego_state,
            self._observation,
            self._centerline,
            self._route_lane_dict,
            self._drivable_area_map,
            self._map_api,
        )

        self._iteration += 1
        return scores

    def last_metrics(self) -> Dict[str, npt.NDArray[np.float64]]:
        """Per-candidate metrics of the last score() call (MultiMetricIndex / WeightedMetricIndex order)."""
        return {
            "multi_metrics": self._scorer._multi_metrics.copy(),       # [3, K] no collision, drivable area, direction
            "weighted_metrics": self._scorer._weighted_metrics.copy(), # [3, K] progress (normalized), ttc, comfort
            "progress_raw": self._scorer._progress_raw.copy(),         # [K] metres along the centerline
        }

    def expert_progress(self, scenario: AbstractScenario, iteration: int) -> float:
        """
        Progress [m] of the logged ego (the human driver) along the same centerline as the candidates, over the
        scored horizon, from its own logged pose at `iteration`. Needs a score() call of this scenario first (the
        centerline). Near the end of the log, where less than the horizon is logged, the available progress is
        scaled up to the full horizon.
        """
        horizon_s = self.horizon_poses * self._proposal_sampling.interval_length
        start = scenario.get_ego_state_at_iteration(iteration)
        future = list(scenario.get_ego_future_trajectory(
            iteration=iteration, time_horizon=horizon_s, num_samples=self.horizon_poses
        ))
        if not future:
            return 0.0
        end = future[-1]
        start_progress, end_progress = self._centerline.project([
            Point(start.center.x, start.center.y), Point(end.center.x, end.center.y),
        ])
        progress = float(end_progress - start_progress)

        duration_s = (end.time_point.time_us - start.time_point.time_us) * 1e-6
        if 0.0 < duration_s < 0.99 * horizon_s:
            progress *= horizon_s / duration_s
        return progress

    def speed_limit_compliance(self) -> npt.NDArray[np.float64]:
        """
        nuPlan's speed_limit_compliance of each candidate of the last score() call, over the scored horizon after LQR
        tracking. PDM's own score leaves this metric out. The limit at a pose is the highest limit of the drivable-area
        lanes containing ego's center (lane connectors: the highest of their incoming and outgoing lanes, as nuPlan
        does); poses outside any lane, or on lanes without a limit, count as no violation.

        Returns:
            scores: [K] in [0, 1]
        """
        return speed_limit_compliance(*self._speeds_and_limits())

    def per_step(self) -> Dict[str, np.ndarray]:
        """
        Per-step labels of the last score() call (needs per_step=True): PerStepPDMScorer.per_step() plus overspeed
        [K, H + 1] m/s (0 at the current state, which the speed-limit metric does not score). Reduced with
        metrics.reduce_per_step they reproduce columns metrics.COMPARED of from_pdm(last_metrics(),
        speed_limit_compliance()).
        """
        assert isinstance(self._scorer, PerStepPDMScorer), "per_step() needs PDMCandidateScorer(per_step=True)"
        out = self._scorer.per_step()
        future = overspeed(*self._speeds_and_limits())
        out["overspeed"] = np.concatenate([np.zeros((len(future), 1)), future], axis=1)
        return out

    def _speeds_and_limits(self):
        """[K, H] speed [m/s] and speed limit [m/s] (NaN: none) at the future scored states of the last score()."""
        states = self._scorer._states[:, 1:]                                  # [K, H, StateIndex.size()], future only
        centers = self._scorer._ego_coords[:, 1:, BBCoordsIndex.CENTER]       # [K, H, 2]
        speeds = np.hypot(states[..., StateIndex.VELOCITY_X], states[..., StateIndex.VELOCITY_Y])

        point_limits = np.full(speeds.shape, np.nan)
        tokens = self._drivable_area_map.tokens
        if len(tokens):
            limits = np.array([self._speed_limit(token) for token in tokens], dtype=np.float64) # [n_polygons]
            inside = self._drivable_area_map.points_in_polygons(centers.reshape(-1, 2))         # [n_polygons, K * H]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning) # all-NaN columns: points outside every lane
                point_limits = np.nanmax(np.where(inside, limits[:, None], np.nan), axis=0).reshape(speeds.shape)

        return speeds, point_limits

    def _speed_limit(self, token: str) -> float:
        """Speed limit [m/s] of a drivable-area map object, NaN if it has none (carparks, missing map data)."""
        if token not in self._speed_limits:
            self._speed_limits[token] = _lookup_speed_limit(self._map_api, token)
        return self._speed_limits[token]


def _lookup_speed_limit(map_api, token: str) -> float:
    lane = map_api.get_map_object(token, SemanticMapLayer.LANE)
    if lane is not None:
        limits = [lane.speed_limit_mps]
    else:
        connector = map_api.get_map_object(token, SemanticMapLayer.LANE_CONNECTOR)
        if connector is None:
            return float("nan") # carpark area
        # As nuPlan's SpeedLimitViolationExtractor for lane connectors
        limits = [edge.speed_limit_mps for edge in connector.incoming_edges + connector.outgoing_edges]
    # nuPlan skips the check unless every limit is known (and non-zero)
    return float(max(limits)) if limits and all(limits) else float("nan")


class PDMLogFutureObservation(PDMObservation):
    """
    PDMObservation whose occupancy maps place every agent at its logged pose at that time, instead of moving the
    current detections at constant velocity. Exact in non-reactive simulation, where agents replay the log.
    Same filtering as PDM (map radius around the current ego, nearest objects per type, past collisions).
    """

    @property
    def num_maps(self) -> int:
        """Occupancy maps per update, one every observation_sample_res steps starting at the current one."""
        return len(range(0, self._observation_samples + self._observation_sample_res, self._observation_sample_res))

    @property
    def map_interval(self) -> float:
        """[s] between consecutive occupancy maps."""
        return self._observation_sample_res * self._sample_interval

    @property
    def unique_objects(self) -> Dict[str, TrackedObject]:
        """Every object of any frame, as first seen (the current detection if it has one)."""
        assert self._initialized, "PDMLogFutureObservation: Has not been updated yet!"
        return self._unique_objects

    def update_from_log(
        self,
        ego_state: EgoState,
        observations: List[Observation],
        traffic_light_data: List[TrafficLightStatusData],
        route_lane_dict: Dict[str, LaneGraphEdgeMapObject],
    ) -> None:
        """
        Args:
            ego_state: current ego state
            observations: num_maps detections, the current ones then the logged ones every map_interval
            traffic_light_data: current traffic lights, held for the whole horizon as PDM does
            route_lane_dict: on-route lanes
        """
        assert len(observations) == self.num_maps, f"expected {self.num_maps} observations, got {len(observations)}"

        traffic_light_tokens, traffic_light_polygons = self._get_traffic_light_geometries(
            traffic_light_data, route_lane_dict
        )
        traffic_light_polygons = np.array(traffic_light_polygons, dtype=np.object_)

        self._occupancy_maps = []
        self._unique_objects = {}
        for observation in observations:
            object_manager = self._get_object_manager(ego_state, observation)
            for token, tracked_object in object_manager.unique_objects.items():
                self._unique_objects.setdefault(token, tracked_object)

            static_tokens, static_coords, dynamic_tokens, dynamic_coords, _ = object_manager.get_nearest_objects(
                ego_state.center.point
            )

            tokens, polygons = [], []
            for object_tokens, coords in ((static_tokens, static_coords), (dynamic_tokens, dynamic_coords)):
                if len(object_tokens) == 0:
                    continue
                # [N, 5, 2] corners + center; overwrite the center with the first corner to close the ring, as PDM does
                coords = coords.reshape(len(object_tokens), len(BBCoordsIndex), 2).copy()
                coords[:, BBCoordsIndex.CENTER] = coords[:, BBCoordsIndex.FRONT_LEFT]
                tokens += list(object_tokens)
                polygons.append(shapely.creation.polygons(coords))

            self._occupancy_maps.append(PDMOccupancyMap(
                tokens + traffic_light_tokens,
                np.concatenate(polygons + [traffic_light_polygons], axis=0),
            ))

        # As PDMObservation.update: remember what ego overlaps now and ignore it from here on
        ego_polygon = ego_state.car_footprint.geometry
        new_collided_track_ids = []
        for token in self._occupancy_maps[0].intersects(ego_polygon):
            if self._red_light_token in token and not ego_polygon.within(self._occupancy_maps[0][token]):
                continue
            new_collided_track_ids.append(token)

        self._collided_track_ids = self._collided_track_ids + new_collided_track_ids
        self._initialized = True


class PDMOracleCandidateScorer(PDMCandidateScorer):
    """
    PDMCandidateScorer with the other agents' logged futures instead of constant-velocity forecasts. Only valid
    in non-reactive simulation; in reactive simulation agents leave the log and the forecast is wrong.
    """

    def __init__(self, map_radius: float = 50.0, proposal_poses: int = 40, interval_length: float = 0.1):
        super().__init__(map_radius=map_radius, proposal_poses=proposal_poses, interval_length=interval_length)
        self._observation = PDMLogFutureObservation(self._trajectory_sampling, self._proposal_sampling, map_radius)
        self.scenario: AbstractScenario = None # set by OracleSelector before each score()

    def _update_observation(self, ego_state: EgoState, current_input: PlannerInput) -> None:
        assert self.scenario is not None, "PDMOracleCandidateScorer needs the scenario"
        _, observation = current_input.history.current_state

        num_future = self._observation.num_maps - 1
        future = list(self.scenario.get_future_tracked_objects(
            iteration=current_input.iteration.index,
            time_horizon=num_future * self._observation.map_interval,
            num_samples=num_future,
        ))
        # Near the end of a log fewer frames exist: hold the last one
        future += [future[-1] if future else observation] * (num_future - len(future))

        self._observation.update_from_log(
            ego_state, [observation] + future, current_input.traffic_light_data, self._route_lane_dict
        )
