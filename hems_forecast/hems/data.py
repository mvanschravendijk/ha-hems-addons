"""Which statistics to use, syncing them from HA, and turning them into
15-minute energy series per component."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .config import Config
from .ha_client import HAClient, power_as_energy, temperature_means
from .store import Store

log = logging.getLogger(__name__)
Q15 = "15min"


@dataclass
class Sources:
    grid_import: list[list[str]] = field(default_factory=list)   # groups in priority order, members summed
    grid_export: list[list[str]] = field(default_factory=list)
    solar: list[str] = field(default_factory=list)               # summed, missing = 0
    heat_pump: str = ""
    heat_pump_power: str = ""    # live power sensor; smoother than the cloud kWh counter where available
    heat_pump_dhw: str = ""      # DHW electricity counter (includes the element)
    dhw_tank_temp: str = ""
    presence: list[str] = field(default_factory=list)   # device trackers of the residents
    washer_device: str = ""     # Miele status entity, e.g. sensor.wasmachine
    dryer_device: str = ""
    ev: str = ""
    washer: str = ""
    dryer: str = ""

    def all_ids(self) -> list[str]:
        ids = [s for g in self.grid_import + self.grid_export for s in g] + self.solar
        ids += [s for s in (self.heat_pump, self.heat_pump_dhw, self.ev, self.washer, self.dryer) if s]
        return sorted(set(ids))

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def resolve_sources(ha: HAClient, cfg: Config) -> Sources:
    """Grid and solar come from the Energy dashboard settings; devices from
    the add-on options, or found by name in the Energy dashboard."""
    prefs = ha.energy_prefs()
    imports, exports, solar = [], [], []
    for src in prefs.get("energy_sources", []):
        t = src.get("type")
        if t == "grid":
            for f in src.get("flow_from", []):
                imports.append(f["stat_energy_from"])
            for f in src.get("flow_to", []):
                exports.append(f["stat_energy_to"])
            if src.get("stat_energy_from"):
                imports.append(src["stat_energy_from"])
            if src.get("stat_energy_to"):
                exports.append(src["stat_energy_to"])
        elif t == "solar" and src.get("stat_energy_from"):
            solar.append(src["stat_energy_from"])

    devices = prefs.get("device_consumption", [])
    log.info("Energy dashboard devices (energy / power):")
    for d in devices:
        log.info("  %s / %s", d.get("stat_consumption"), _power_of(d) or "-")

    def find(option: str, pattern: str) -> str:
        if option:
            return option
        for d in devices:
            if re.search(pattern, (d.get("name") or "") + " " + d["stat_consumption"], re.I):
                return d["stat_consumption"]
        return ""

    src = Sources(
        grid_import=[imports] if imports else [],
        grid_export=[exports] if exports else [],
        solar=solar,
        heat_pump=cfg.heat_pump,
        heat_pump_dhw=cfg.heat_pump_dhw,
        dhw_tank_temp=cfg.dhw_tank_temp,
        heat_pump_power=cfg.heat_pump_power or next(
            (_power_of(d) for d in devices if d.get("stat_consumption") == cfg.heat_pump and _power_of(d)), ""),
        ev=find(cfg.ev, r"peblar|\bev\b|laadpaal|charger"),
        washer=find(cfg.washer, r"wasmachine|washer|washing"),
        dryer=find(cfg.dryer, r"droger|dryer"),
    )

    # Fallback for hours before the P1 meter: Tibber's hourly statistics.
    sum_ids = None
    imp_fb, exp_fb = list(cfg.grid_import_fallback), list(cfg.grid_export_fallback)
    if not imp_fb or not exp_fb:
        sum_ids = ha.list_sum_statistic_ids()
    if not imp_fb:
        imp_fb = [s for s in sum_ids if s.startswith("tibber:energy_consumption")]
    if not exp_fb:
        exp_fb = [s for s in sum_ids if s.startswith("tibber:energy_production")]
    if imp_fb:
        src.grid_import.append(imp_fb)
    if exp_fb:
        src.grid_export.append(exp_fb)

    # Miele status entities: option, or the energy sensor without "_energy_consumption"
    def device(option: str, energy: str) -> str:
        if option:
            return option
        for suf in ("_energy_consumption", "_energieverbruik", "_energy"):
            if energy.endswith(suf):
                return energy[: -len(suf)]
        return ""
    src.washer_device = device(cfg.washer_device, src.washer)
    src.dryer_device = device(cfg.dryer_device, src.dryer)

    # presence: configured trackers, or the phones (companion app: GPS + battery level)
    if cfg.presence_trackers:
        src.presence = list(cfg.presence_trackers)
    else:
        try:
            src.presence = sorted(
                s["entity_id"] for s in ha.get_states()
                if s["entity_id"].startswith("device_tracker.")
                and s.get("attributes", {}).get("source_type") == "gps"
                and "battery_level" in s.get("attributes", {}))
        except Exception as exc:
            log.warning("could not list device trackers: %s", exc)
    log.info("Resolved sources: %s", src.as_dict())
    return src


def _power_of(device: dict) -> str:
    """Power sensor set for a device in the Energy dashboard (newer HA versions)."""
    for key in ("stat_rate", "stat_power", "stat_power_consumption"):
        if device.get(key):
            return device[key]
    return ""


def sync(ha: HAClient, store: Store, src: Sources, days: float, include_5min: bool = True):
    now = datetime.now(timezone.utc)
    ids = src.all_ids()
    n = store.put_stats("hour", ha.statistics_change(ids, now - timedelta(days=days), now, "hour"))
    m = 0
    if include_5min:
        m = store.put_stats("5minute", ha.statistics_change(
            ids, now - timedelta(days=min(days, 10)), now, "5minute"))
    if src.heat_pump_power:
        pw = [src.heat_pump_power]
        n += store.put_stats("hour", power_as_energy(ha, pw, now - timedelta(days=days), now, "hour"))
        if include_5min:
            m += store.put_stats("5minute", power_as_energy(ha, pw, now - timedelta(days=min(days, 10)), now, "5minute"))
    if src.dhw_tank_temp:
        tt = [src.dhw_tank_temp]
        n += store.put_stats("hour", temperature_means(ha, tt, now - timedelta(days=days), now, "hour"))
        if include_5min:
            m += store.put_stats("5minute", temperature_means(ha, tt, now - timedelta(days=min(days, 10)), now, "5minute"))
    log.info("Synced %.1f days: %d hourly, %d 5-minute rows", days, n, m)


def q15_series(store: Store, stat_id: str, start: pd.Timestamp) -> pd.Series:
    """15-min kWh: from 5-minute statistics where an hour is fully covered,
    otherwise the hourly value spread evenly over its four quarters."""
    if not stat_id:
        return pd.Series(dtype=float)
    hourly = store.get_stats(stat_id, "hour", int(start.timestamp()))
    q = pd.Series(dtype=float)
    if not hourly.empty:
        q = pd.concat([(hourly / 4).set_axis(hourly.index + pd.Timedelta(minutes=15 * k))
                       for k in range(4)]).sort_index()
    five = store.get_stats(stat_id, "5minute", int(start.timestamp()))
    if not five.empty:
        g = five.groupby(five.index.floor(Q15))
        fq = g.sum()[g.count() == 3]
        full_hours = fq.groupby(fq.index.floor("h")).transform("count") == 4
        fq = fq[full_hours]
        q = fq.combine_first(q) if not q.empty else fq
    return q.sort_index()


def sync_presence(ha: HAClient, store: Store, src: Sources, days: float):
    """Number of residents at home per 15 min, from the trackers' recorder history."""
    if not src.presence:
        return
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days)
    try:
        hist = ha.history(src.presence, start, now)
    except Exception as exc:
        log.warning("presence history: %s", exc)
        return
    idx = pd.date_range(pd.Timestamp(start).ceil(Q15), pd.Timestamp(now).floor(Q15), freq=Q15, tz="UTC")
    total = pd.Series(0.0, index=idx)
    known = pd.Series(True, index=idx)
    for eid in src.presence:
        rows = [(t, st) for t, st in hist.get(eid, []) if st not in (None, "unknown", "unavailable")]
        if not rows:
            known[:] = False
            continue
        s = pd.Series([1.0 if st == "home" else 0.0 for _, st in rows],
                      index=pd.DatetimeIndex([t for t, _ in rows])).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        at = s.reindex(s.index.union(idx)).ffill().reindex(idx)   # state at each slot boundary
        known &= at.notna()
        total = total + at.fillna(0)
    store.put_presence(total[known])


def q15_mean(store: Store, key: str, start: pd.Timestamp) -> pd.Series:
    """15-min mean of a mean-type statistic (e.g. temperature): 5-minute
    means where available, else the hourly mean repeated."""
    hourly = store.get_stats(key, "hour", int(start.timestamp()))
    q = pd.Series(dtype=float)
    if not hourly.empty:
        q = pd.concat([hourly.set_axis(hourly.index + pd.Timedelta(minutes=15 * k)) for k in range(4)]).sort_index()
    five = store.get_stats(key, "5minute", int(start.timestamp()))
    if not five.empty:
        fq = five.groupby(five.index.floor(Q15)).mean()
        q = fq.combine_first(q) if not q.empty else fq
    return q.sort_index()


def _group_series(store: Store, groups: list[list[str]], start) -> pd.Series:
    out = None
    for g in groups:
        parts = [q15_series(store, s, start) for s in g]
        if any(p.empty for p in parts):
            continue
        s = pd.concat(parts, axis=1).sum(axis=1, min_count=len(parts))
        s = s.where(pd.concat(parts, axis=1).notna().all(axis=1))
        out = s if out is None else out.combine_first(s)
    return out if out is not None else pd.Series(dtype=float)


def component_actuals(store: Store, src: Sources, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """kWh per 15-min slot per component. Only complete slots (< end)."""
    idx = pd.date_range(start.floor(Q15), end.floor(Q15), freq=Q15, inclusive="left", tz="UTC")
    imp = _group_series(store, src.grid_import, start).reindex(idx)
    exp = _group_series(store, src.grid_export, start).reindex(idx)
    solar_parts = [q15_series(store, s, start).reindex(idx) for s in src.solar]
    solar = pd.concat(solar_parts, axis=1).sum(axis=1, min_count=1).fillna(0) if solar_parts else 0
    total = imp - exp.fillna(0) + solar

    def dev(sid, fill0):
        s = q15_series(store, sid, start).reindex(idx)
        return s.fillna(0) if fill0 else s

    hp = dev(src.heat_pump, False) if src.heat_pump else pd.Series(np.nan, index=idx)
    if src.heat_pump_power:
        # where the live power sensor has statistics, use it (1-min updates) instead of
        # the cloud counter that moves in 0.1 kWh steps
        hp = dev("mean:" + src.heat_pump_power, False).combine_first(hp)
    ev = dev(src.ev, True) if src.ev else pd.Series(0.0, index=idx)   # no home charging before the Peblar
    wd = (dev(src.washer, True) if src.washer else 0) + (dev(src.dryer, True) if src.dryer else 0)
    if not isinstance(wd, pd.Series):
        wd = pd.Series(np.nan, index=idx)

    df = pd.DataFrame(index=idx)
    df["total"] = total
    df["solar"] = solar if isinstance(solar, pd.Series) else pd.Series(0.0, index=idx)
    df["ev"] = ev
    df["house"] = total - ev
    df["heat_pump"] = hp
    df["washer_dryer"] = wd
    df["washer"] = dev(src.washer, True) if src.washer else np.nan
    df["dryer"] = dev(src.dryer, True) if src.dryer else np.nan
    df["rest"] = total - ev - hp - wd
    dhw = dev(src.heat_pump_dhw, False) if src.heat_pump_dhw else pd.Series(np.nan, index=idx)
    df["hp_dhw"] = dhw.clip(lower=0, upper=hp)   # DHW can't exceed the total in a slot
    df["hp_heating"] = (hp - dhw.fillna(0)).clip(lower=0)
    pres = store.get_presence()
    df["n_home"] = pres.reindex(idx) if not pres.empty else np.nan
    df["tank_temp"] = (q15_mean(store, "temp:" + src.dhw_tank_temp, start).reindex(idx)
                       if src.dhw_tank_temp else np.nan)
    return df
