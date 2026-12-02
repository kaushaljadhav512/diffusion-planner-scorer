"""Selectors that drive exactly like vanilla DP, pdm_sl and ps_safety and record every planning step for the demo
videos (scripts/viz/render_demo.py). Not part of the package: run_sim.sh loads them through SELECTOR_TARGET_OVERRIDE
with scripts/viz on PYTHONPATH (scripts/viz/run_demo_sims.sh).

Per step: the ego box, the other agents' boxes, traffic-light states, the K candidates in global coordinates, the
selector's score per candidate (pdm_sl, ps_safety) and its pick. Per scenario: the map polygons around the driven path
(roadblocks, lanes and their centerlines, crosswalks, car parks) and the route. Written to <out_dir>/record.pkl after
every step, so a finished simulation leaves the complete record.
"""
import os
import pickle
from pathlib import Path

import numpy as np

from diffusion_planner.scorer.selectors import FirstSample, PDMSpeedLimitSelector, VerifierExpertProgressSelector

MAP_RADIUS = 80.0   # metres of map gathered around ego
MAP_REQUERY = 20.0  # gather again after ego moves this far


class _Recorder:
    def _rec_setup(self, out_dir: str, label: str) -> None:
        self._rec_out = Path(out_dir)
        self._rec_label = label

    def _rec_init(self, initialization) -> None:
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer

        self._layers = {
            "roadblock": SemanticMapLayer.ROADBLOCK, "roadblock_connector": SemanticMapLayer.ROADBLOCK_CONNECTOR,
            "lane": SemanticMapLayer.LANE, "lane_connector": SemanticMapLayer.LANE_CONNECTOR,
            "crosswalk": SemanticMapLayer.CROSSWALK, "carpark": SemanticMapLayer.CARPARK_AREA,
        }
        self._map = initialization.map_api
        self._route = [str(r) for r in initialization.route_roadblock_ids]
        self._polys = {name: {} for name in self._layers}
        self._lines = {}
        self._frames = []
        self._last_query = None

    def _rec_map(self, x: float, y: float) -> None:
        from nuplan.common.actor_state.state_representation import Point2D

        if self._last_query is not None and np.hypot(x - self._last_query[0], y - self._last_query[1]) < MAP_REQUERY:
            return
        self._last_query = (x, y)
        objects = self._map.get_proximal_map_objects(Point2D(x, y), MAP_RADIUS, list(self._layers.values()))
        for name, layer in self._layers.items():
            for obj in objects[layer]:
                if obj.id in self._polys[name]:
                    continue
                self._polys[name][obj.id] = np.asarray(obj.polygon.exterior.coords, dtype=np.float32)
                if name in ("lane", "lane_connector"):
                    path = obj.baseline_path.discrete_path
                    self._lines[obj.id] = np.asarray([[s.x, s.y] for s in path], dtype=np.float32)

    def _rec_step(self, candidates, context, pick: int, scores) -> None:
        ego_state, observation = context.planner_input.history.current_state
        rear = ego_state.rear_axle
        self._rec_map(rear.x, rear.y)

        # Candidates are in ego's rear-axle frame (DP's output frame); [B, K, P, T, 4], P = 0 is ego
        local = candidates[0, :, 0, :, :2].detach().cpu().numpy().astype(np.float64)       # [K, T, 2]
        c, s = np.cos(rear.heading), np.sin(rear.heading)
        rotation = np.array([[c, -s], [s, c]])
        plans = local @ rotation.T + np.array([rear.x, rear.y])

        agents = []
        for obj in observation.tracked_objects.tracked_objects:
            box = obj.box
            agents.append((obj.tracked_object_type.name, box.center.x, box.center.y, box.center.heading,
                           box.length, box.width, str(getattr(obj, "track_token", ""))))
        lights = {str(d.lane_connector_id): d.status.name for d in context.planner_input.traffic_light_data}
        centre, params = ego_state.center, ego_state.car_footprint.vehicle_parameters
        self._frames.append(dict(
            iteration=int(context.planner_input.iteration.index),
            ego=(centre.x, centre.y, centre.heading, params.length, params.width),
            speed=float(ego_state.dynamic_car_state.speed),
            plans=plans.astype(np.float32), pick=int(pick),
            scores=None if scores is None else np.asarray(scores, dtype=np.float32),
            agents=agents, lights=lights,
        ))

        self._rec_out.mkdir(parents=True, exist_ok=True)
        tmp = self._rec_out / "record.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(dict(label=self._rec_label, route=self._route, polys=self._polys, lines=self._lines,
                             frames=self._frames), f)
        os.replace(tmp, self._rec_out / "record.pkl")


class RecordFirst(_Recorder, FirstSample):
    """Vanilla DP (candidate 0) with recording."""

    def __init__(self, out_dir: str, label: str = "vanilla DP"):
        super().__init__()
        self._rec_setup(out_dir, label)

    def initialize(self, initialization) -> None:
        super().initialize(initialization)
        self._rec_init(initialization)

    def select(self, candidates, context):
        picks = super().select(candidates, context)
        self._rec_step(candidates, context, int(picks[0]), None)
        return picks


class RecordPDMSL(_Recorder, PDMSpeedLimitSelector):
    """pdm_sl with recording; scores are its combined PDM+SL scores."""

    def __init__(self, out_dir: str, label: str = "pdm_sl", **kwargs):
        super().__init__(**kwargs)
        self._rec_setup(out_dir, label)

    def initialize(self, initialization) -> None:
        super().initialize(initialization)
        self._rec_init(initialization)

    def select(self, candidates, context):
        picks = super().select(candidates, context)
        self._rec_step(candidates, context, int(picks[0]), self.last_scores)
        return picks


class RecordVerifierEP(_Recorder, VerifierExpertProgressSelector):
    """verifier_ep_cv (ps_safety) with recording; scores are the verifier's combined scores."""

    def __init__(self, ckpt_path: str, args_file: str, out_dir: str, device: str = "cuda",
                 raw_source: str = "predicted", label: str = "ps_safety"):
        super().__init__(ckpt_path=ckpt_path, args_file=args_file, device=device, raw_source=raw_source)
        self._rec_setup(out_dir, label)

    def initialize(self, initialization) -> None:
        super().initialize(initialization)
        self._rec_init(initialization)

    def select(self, candidates, context):
        picks = super().select(candidates, context)
        self._rec_step(candidates, context, int(picks[0]), self.last_scores)
        return picks
