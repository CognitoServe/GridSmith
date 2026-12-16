"""Shared imperfect-sensor and AI-fallback helpers for real-world robustness checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Bounded count/wait noise and vehicle dropout configuration for sensors."""

    count_rel_noise: float = 0.0
    wait_rel_noise: float = 0.0
    invisible_veh_prob: float = 0.0
    seed: int = 0

    @property
    def enabled(self) -> bool:
        return (
            self.count_rel_noise > 0.0
            or self.wait_rel_noise > 0.0
            or self.invisible_veh_prob > 0.0
        )


def sensor_config_from_cfg(cfg: dict, seed: int = 0) -> SensorNoiseConfig:
    """Build SensorNoiseConfig from [final_eval] settings in config/settings.toml."""
    fe = cfg.get("final_eval", {})
    return SensorNoiseConfig(
        count_rel_noise=float(fe.get("noise_count_rel", 0.20)),
        wait_rel_noise=float(fe.get("noise_wait_rel", 0.30)),
        invisible_veh_prob=float(fe.get("noise_invisible_prob", 0.10)),
        seed=int(seed),
    )


class SensorFeed:
    """Uniform sensor perception adapter with optional dropout, count noise, and wait noise.

    Hard safety checks inside SafeSumoEnvironment always use true physics directly; only
    controller detector reads and RL cycle observations pass through SensorFeed.
    """

    def __init__(self, cfg: Optional[SensorNoiseConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else SensorNoiseConfig()
        self.enabled = self.cfg.enabled
        self.rng = np.random.default_rng(int(self.cfg.seed))
        self._visible_cache: dict[str, bool] = {}

    def is_visible(self, veh_id: str) -> bool:
        """Return persistent per-vehicle detection visibility."""
        if not self.enabled or self.cfg.invisible_veh_prob <= 0.0:
            return True
        vis = self._visible_cache.get(veh_id)
        if vis is None:
            vis = bool(self.rng.random() >= self.cfg.invisible_veh_prob)
            self._visible_cache[veh_id] = vis
        return vis

    def filter_visible(self, veh_ids: Iterable[str]) -> list[str]:
        """Filter vehicle IDs through the dropout sensor."""
        if not self.enabled or self.cfg.invisible_veh_prob <= 0.0:
            return list(veh_ids)
        return [vid for vid in veh_ids if self.is_visible(vid)]

    def lane_vehicle_ids(self, sumo, lane_id: str) -> list[str]:
        """Return detected vehicle IDs currently on lane_id."""
        vids = sumo.lane.getLastStepVehicleIDs(lane_id)
        return self.filter_visible(vids)

    def scale_count(self, value: float, as_int: bool = False) -> float:
        """Apply symmetric relative multiplicative noise (+-count_rel_noise) clipped >= 0."""
        val = max(0.0, float(value))
        if not self.enabled or self.cfg.count_rel_noise <= 0.0 or val <= 0.0:
            return int(round(val)) if as_int else val
        c = float(self.cfg.count_rel_noise)
        factor = float(self.rng.uniform(max(0.0, 1.0 - c), 1.0 + c))
        out = max(0.0, val * factor)
        return int(round(out)) if as_int else float(out)

    def scale_wait(self, wait_s: float) -> float:
        """Apply symmetric relative multiplicative noise (+-wait_rel_noise) clipped >= 0."""
        val = max(0.0, float(wait_s))
        if not self.enabled or self.cfg.wait_rel_noise <= 0.0 or val <= 0.0:
            return val
        w = float(self.cfg.wait_rel_noise)
        factor = float(self.rng.uniform(max(0.0, 1.0 - w), 1.0 + w))
        return max(0.0, val * factor)

    def lane_halting_count(self, sumo, lane_id: str) -> int:
        """Return sensed stopped vehicle count on lane_id (filtered + noisy)."""
        if not self.enabled:
            return int(sumo.lane.getLastStepHaltingNumber(lane_id))
        vis_ids = self.lane_vehicle_ids(sumo, lane_id)
        raw_halt = 0
        for vid in vis_ids:
            if float(sumo.vehicle.getSpeed(vid)) < 0.1:
                raw_halt += 1
        return int(self.scale_count(raw_halt, as_int=True))

    def vehicle_wait_s(self, sumo, veh_id: str) -> float:
        """Return sensed accumulated wait time (s) for one visible vehicle."""
        raw_w = float(sumo.vehicle.getWaitingTime(veh_id))
        return self.scale_wait(raw_w)

    def movement_has_call(self, sumo, kernel, mov_idx: int, zone_m: Optional[float] = None) -> bool:
        """Sensor-noisy call check mirroring SafeTrafficSignal.movement_has_call."""
        if not self.enabled:
            return kernel.movement_has_call(mov_idx, zone_m=zone_m)
        thresh = kernel.call_zone_m if zone_m is None else float(zone_m)
        for lane in kernel.mov_in_lanes[mov_idx]:
            if self.lane_halting_count(sumo, lane) > 0:
                return True
            lane_len = kernel.lane_lengths[lane]
            for veh_id in self.lane_vehicle_ids(sumo, lane):
                if float(sumo.vehicle.getSpeed(veh_id)) < 1.0:
                    return True
                if (lane_len - float(sumo.vehicle.getLanePosition(veh_id))) <= thresh:
                    return True
        return False
