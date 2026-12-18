"""Add-on options (from /data/options.json) and paths."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

DATA_DIR = Path(os.environ.get("HEMS_DATA", "/data"))
OPTIONS_PATH = Path(os.environ.get("HEMS_OPTIONS", DATA_DIR / "options.json"))
VERSION = "0.6.1"


@dataclass
class Config:
    heat_pump: str = "sensor.swcv_62k3_total"
    heat_pump_power: str = ""
    heat_pump_dhw: str = "sensor.swcv_62k3_domestic_hot_water"
    dhw_tank_temp: str = "sensor.swcv_62k3_dhw"
    cheapest_block_sensor: str = "binary_sensor.my_cheapest_hours"
    dhw_boost_below: float = 52.0
    dhw_rescue_below: float = 50.0
    dhw_boost_target: float = 57.5
    presence_trackers: list[str] = field(default_factory=list)
    washer_device: str = ""
    ev_planner: bool = True
    dhw_plan_min_rise_k: float = 5.0      # unused since 0.6.0 (= dhw_hysteresis)
    dhw_hysteresis: float = 5.0           # used when no hysteresis entity is found
    dhw_hysteresis_entity: str = ""
    dhw_base: float = 50.0
    dhw_plan_targets: list[float] = field(default_factory=list)
    dhw_start_penalty_eur: float = 0.10
    grid_limit_a: float = 23.0
    dryer_device: str = ""
    ev: str = ""
    washer: str = ""
    dryer: str = ""
    grid_import_fallback: list[str] = field(default_factory=list)
    grid_export_fallback: list[str] = field(default_factory=list)
    regime_dates: list[str] = field(default_factory=list)
    solar_incomplete_until: str = ""
    history_days: int = 400
    train_hour: int = 3
    mqtt_prefix: str = "hems"
    log_level: str = "info"


def load_config() -> Config:
    cfg = Config()
    if OPTIONS_PATH.exists():
        raw = json.loads(OPTIONS_PATH.read_text())
        for f in fields(Config):
            if f.name in raw and raw[f.name] is not None:
                setattr(cfg, f.name, raw[f.name])
    return cfg
