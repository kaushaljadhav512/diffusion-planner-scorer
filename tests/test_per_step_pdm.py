"""
PerStepPDMScorer against tuplan's PDMScorer on a synthetic scene: same scores and first-failure steps, and its
per-step arrays reduce (metrics.reduce_per_step) to the same collision, drivable-area, direction and TTC metrics.
Needs nuplan-devkit and tuplan_garage (skipped otherwise), no map or nuPlan data.

    pytest tests/test_per_step_pdm.py
"""
import numpy as np
import pytest

pytest.importorskip("nuplan")
pytest.importorskip("tuplan_garage")

from shapely.geometry import box
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex, StateIndex, WeightedMetricIndex,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath

from diffusion_planner.scorer.metrics import reduce_per_step
from diffusion_planner.scorer.pdm_scoring import PerStepPDMScorer

H, DT = 40, 0.1
TRAJECTORY = TrajectorySampling(num_poses=80, interval_length=DT)
PROPOSALS = TrajectorySampling(num_poses=H, interval_length=DT)


class _FakeMap:
    def is_in_layer(self, point, layer):
        return False


def _ego_state():
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(0.0, 0.0, 0.0), rear_axle_velocity_2d=StateVector2D(8.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0), tire_steering_angle=0.0, time_point=TimePoint(0),
        vehicle_parameters=get_pacifica_parameters())


def _meta(i):
    return SceneObjectMetadata(timestamp_us=0, token=f"tok{i}", track_id=i, track_token=f"track{i}")


def _observation(ego_state):
    objects = [
        # a stopped car 30 m ahead in ego's lane
        Agent(TrackedObjectType.VEHICLE, OrientedBox(StateSE2(30.0, 0.0, 0.0), 4.5, 2.0, 1.5),
              StateVector2D(0.0, 0.0), _meta(0)),
        # a pedestrian walking into ego's lane 18 m ahead
        Agent(TrackedObjectType.PEDESTRIAN, OrientedBox(StateSE2(18.0, -4.0, np.pi / 2), 0.6, 0.6, 1.8),
              StateVector2D(0.0, 1.5), _meta(1)),
        # a cone in the oncoming lane
        StaticObject(TrackedObjectType.TRAFFIC_CONE, OrientedBox(StateSE2(14.0, 4.0, 0.0), 0.5, 0.5, 1.0), _meta(2)),
    ]
    observation = PDMObservation(TRAJECTORY, PROPOSALS, map_radius=50.0)
    observation.update(ego_state, DetectionsTracks(TrackedObjects(objects)), [], {"lane_a": object()})
    return observation


def _states():
    """[K, H + 1, StateIndex.size()]: (speed m/s, final lateral offset m) per candidate."""
    plans = [(3.0, 0.0), (8.0, 0.0), (12.0, 0.0), (8.0, 4.0), (6.0, -6.0), (0.0, 0.0), (10.0, 4.0)]
    t = np.arange(H + 1) * DT
    states = np.zeros((len(plans), H + 1, StateIndex.size()))
    for k, (v, dy) in enumerate(plans):
        lateral = dy * np.clip(t / 2.0, 0, 1)          # reach the offset after 2 s
        states[k, :, StateIndex.X] = v * t
        states[k, :, StateIndex.Y] = lateral
        states[k, :, StateIndex.HEADING] = np.arctan2(np.gradient(lateral, DT), max(v, 1e-3))
        states[k, :, StateIndex.VELOCITY_X] = v
    return states


def _score(scorer_cls):
    ego = _ego_state()
    scorer = scorer_cls(PROPOSALS)
    route = {"lane_a": object()}
    drivable = PDMOccupancyMap(["lane_a", "lane_b"], [box(-10, -2, 200, 2), box(-10, 2, 200, 6)])
    centerline = PDMPath([StateSE2(x, 0.0, 0.0) for x in np.linspace(-10, 200, 211)])
    scores = scorer.score_proposals(_states(), ego, _observation(ego), centerline, route, drivable, _FakeMap())
    return scorer, scores


def test_per_step_scorer_matches_pdm_scorer():
    base, base_scores = _score(PDMScorer)
    per_step, scores = _score(PerStepPDMScorer)

    np.testing.assert_array_equal(scores, base_scores)
    np.testing.assert_array_equal(per_step._multi_metrics, base._multi_metrics)
    np.testing.assert_array_equal(per_step._weighted_metrics, base._weighted_metrics)
    np.testing.assert_array_equal(per_step._collision_time_idcs, base._collision_time_idcs)
    np.testing.assert_array_equal(per_step._ttc_time_idcs, base._ttc_time_idcs)

    # The scene exercises the metrics: some candidates collide, fail TTC, leave the road and drive oncoming
    multi = base._multi_metrics
    assert (multi[MultiMetricIndex.NO_COLLISION] < 1).any()
    assert (multi[MultiMetricIndex.DRIVABLE_AREA] < 1).any()
    assert (multi[MultiMetricIndex.DRIVING_DIRECTION] < 1).any()
    assert (base._weighted_metrics[WeightedMetricIndex.TTC] < 1).any()
    assert (multi.prod(axis=0) == 1).any()


def test_per_step_arrays_reduce_to_pdm_metrics():
    scorer, _ = _score(PerStepPDMScorer)
    arrays = scorer.per_step()
    K = scorer._num_proposals
    arrays["overspeed"] = np.zeros((K, H + 1))
    reduced = reduce_per_step(arrays)

    multi, weighted = scorer._multi_metrics, scorer._weighted_metrics
    np.testing.assert_array_equal(reduced[:, 0], multi[MultiMetricIndex.NO_COLLISION])
    np.testing.assert_array_equal(reduced[:, 1], multi[MultiMetricIndex.DRIVABLE_AREA])
    np.testing.assert_array_equal(reduced[:, 2], multi[MultiMetricIndex.DRIVING_DIRECTION])
    np.testing.assert_array_equal(reduced[:, 4], weighted[WeightedMetricIndex.TTC])

    # The first failing step of each per-step array is PDM's own first-failure index
    for k in range(K):
        coll = np.flatnonzero(arrays["coll_fail"][k] > 0)
        ttc = np.flatnonzero(arrays["ttc_fail"][k])
        assert (coll[0] if len(coll) else np.inf) == scorer._collision_time_idcs[k]
        assert (ttc[0] if len(ttc) else np.inf) == scorer._ttc_time_idcs[k]
        assert (arrays["coll_type"][k] >= 0) == (len(coll) > 0)
        assert np.isfinite(arrays["coll_xy"][k]).all() == (len(coll) > 0)
    assert ((arrays["ttc_offset"] < PerStepPDMScorer.TTC_NONE) == arrays["ttc_fail"]).all()
