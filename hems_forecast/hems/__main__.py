"""Add-on entry point: sync data, train nightly, forecast every 15 min."""
from __future__ import annotations

import logging
import threading
import time
import traceback

import pandas as pd

from . import weather
from .config import DATA_DIR, VERSION, load_config
from .data import resolve_sources, sync, sync_presence
from .engine import Engine
from .ha_client import HAClient
from .publish import Publisher, mqtt_service
from .model import COMPONENTS
from .plans import make_extras
from .store import Store

log = logging.getLogger("hems")


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def main():
    cfg = load_config()
    logging.basicConfig(level=cfg.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log.info("HEMS Forecaster %s starting", VERSION)

    ha = HAClient()
    hacfg = ha.get_config()
    lat, lon, tz = hacfg["latitude"], hacfg["longitude"], hacfg.get("time_zone", "Europe/Amsterdam")
    store = Store(DATA_DIR / "hems.db")
    src = resolve_sources(ha, cfg)

    wake = threading.Event()
    commands: list[str] = []

    def on_command(cmd: str):
        commands.append(cmd)
        wake.set()

    pub = Publisher(cfg.mqtt_prefix, on_command)
    pub.connect(mqtt_service())
    pub.discovery(COMPONENTS + ("hp_heating", "hp_dhw", "solar", "tank_temp", "price", "ev", "total"),
                  {"tank_temp": "°C", "price": "EUR/kWh"})
    if cfg.ev_planner:
        pub._sensor("ev_plan", "EV plan (add-on)", icon="mdi:calendar-clock")
    pub._sensor("dhw_plan", "Boiler plan (add-on)", icon="mdi:water-boiler-auto")

    # initial history
    # full history on the first start and whenever the set of sources changed
    full = store.get_meta("history_synced") is None or store.get_meta("synced_sources") != src.as_dict()
    sync(ha, store, src, cfg.history_days if full else 3)
    store.set_meta("history_synced", utcnow().isoformat())
    store.set_meta("synced_sources", src.as_dict())
    sync_presence(ha, store, src, 10)
    weather.update(store, lat, lon, cfg.history_days)
    last_weather = time.monotonic()

    engine = Engine(store, src, tz, cfg.regime_dates, cfg.history_days, DATA_DIR / "models.pkl",
                    cfg.solar_incomplete_until,
                    (cfg.dhw_boost_target - cfg.dhw_hysteresis - 0.5, cfg.dhw_rescue_below, cfg.dhw_boost_target),
                    cfg.cheapest_block_sensor)
    status = {"version": VERSION, "sources": src.as_dict(), "last_train": store.get_meta("last_train")}

    # DHW hysteresis straight from the heat pump (BenPru number.*_dhw_hysteresis), else the option
    hyst_entity = cfg.dhw_hysteresis_entity
    if not hyst_entity:
        try:
            hyst_entity = next((s["entity_id"] for s in ha.get_states()
                                if s["entity_id"].startswith("number.") and s["entity_id"].endswith("_dhw_hysteresis")), "")
        except Exception:
            hyst_entity = ""
    engine.hysteresis_entity = hyst_entity
    engine.refresh_hysteresis(ha)
    status["dhw_hysteresis"] = {"entity": hyst_entity or None, "value": engine.dhw_hysteresis}
    log.info("DHW hysteresis: %s K (%s)", engine.dhw_hysteresis, hyst_entity or "option dhw_hysteresis")
    last_train_day = store.get_meta("last_train_day")
    # retrain right away after an update or a change of sources (models may be outdated)
    if not engine.models or full or store.get_meta("model_version") != VERSION:
        try:
            status["last_train"] = engine.train(utcnow())
            store.set_meta("model_version", VERSION)
            last_train_day = utcnow().tz_convert(tz).date().isoformat()
            store.set_meta("last_train_day", last_train_day)
        except Exception as exc:  # keep running; the loop retries training
            log.error("initial training failed: %s\n%s", exc, traceback.format_exc())
            status["error"] = f"training: {exc}"
            last_train_day = None
    while True:
        now = utcnow()
        try:
            if commands and "retrain" in commands:
                last_train_day = None
            if commands and "resync" in commands:
                sync(ha, store, src, cfg.history_days)
            commands.clear()

            sync(ha, store, src, 1)
            sync_presence(ha, store, src, 1)
            if time.monotonic() - last_weather > 3600:
                weather.update(store, lat, lon, cfg.history_days)
                last_weather = time.monotonic()
                store.prune_5min(int(now.timestamp()) - 12 * 86400)

            local = now.tz_convert(tz)
            today = local.date().isoformat()
            if last_train_day != today and (local.hour >= cfg.train_hour or last_train_day is None):
                t0 = time.monotonic()
                status["last_train"] = engine.train(now)
                store.set_meta("model_version", VERSION)
                status["train_seconds"] = round(time.monotonic() - t0, 1)
                last_train_day = today
                store.set_meta("last_train_day", today)

            t0 = time.monotonic()
            pub.online()  # re-assert availability every cycle (guards against a late LWT after a restart)
            status["scores"] = engine.cycle(now, pub, ha, make_extras(engine, ha, pub, cfg, status))
            status["last_run"] = now.isoformat()
            status["run_seconds"] = round(time.monotonic() - t0, 1)
            status.pop("error", None)
            pub.state("forecaster_status", "ok", status)
            log.info("cycle done in %.1f s: %s", status["run_seconds"],
                     {c: v["mae"] for c, v in status["scores"].items()})
        except Exception as exc:
            log.error("cycle failed: %s\n%s", exc, traceback.format_exc())
            status["error"] = str(exc)[:300]
            try:
                pub.state("forecaster_status", "error", status)
            except Exception:
                pass
            wake.wait(60)          # try again in a minute instead of waiting for the next quarter
            wake.clear()
            continue

        # next run: 1 minute after the next quarter (statistics are then complete)
        t = time.time()
        nxt = (t // 900 + 1) * 900 + 60
        wake.wait(max(5.0, nxt - t))
        wake.clear()


if __name__ == "__main__":
    main()
