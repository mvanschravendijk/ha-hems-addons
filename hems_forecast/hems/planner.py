"""EV planner v1 – same idea as the Jinja planner in ev_smart_charging.yaml, with
better inputs and no template limits:

- house load from the forecaster (P50; its P90 also caps charging under the
  grid connection limit), solar from the forecaster (Helios; P10 when "plan
  conservatively" is on), Tibber prices with an estimate for unknown slots
- the whole period until the ready-by time (not only 48 slots)

Per 15-min slot it offers up to two chunks of energy:
  solar  – forecast surplus (solar − house), valued at the export value (price − markup)
  blend  – partial sun at the 6 A minimum, grid tops up (blended cost)
  grid   – the rest of the charger capacity at the import price
and picks the cheapest chunks until the kWh needed are covered.

Home Assistant keeps doing the control; this module only publishes the plan.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
SLOT = pd.Timedelta(minutes=15)
EFF = 0.9          # charging efficiency (grid → battery)
V = 230


def _num(st: dict | None, default: float) -> float:
    try:
        return float(st["state"])
    except (TypeError, ValueError, KeyError):
        return default


def read_inputs(ha) -> dict:
    def g(e):
        try:
            return ha.get_state(e)
        except Exception:
            return None
    ready = g("input_datetime.ev_ready_by") or {}
    return {
        "soc": _num(g("sensor.ev_soc"), -1),
        "target": _num(g("input_number.ev_target_soc"), 80),
        "cap": _num(g("input_number.ev_battery_kwh"), 60),
        "max_a": _num(g("input_number.ev_max_amps"), 16),
        "phases": int(_num(g("input_number.ev_phases"), 3)),
        "markup": _num(g("input_number.ev_import_markup"), 0.15),
        "always_below": _num(g("input_number.ev_price_always_charge"), 0.0),
        "conservative": (g("input_boolean.ev_plan_conservative") or {}).get("state") == "on",
        "auto_phase": (g("input_boolean.ev_auto_phase_switch") or {}).get("state") == "on",
        "mode": (g("input_select.ev_charge_mode") or {}).get("state", "Smart"),
        "session": (g("sensor.ev_session_type") or {}).get("state", "none"),
        "ready_ts": float((ready.get("attributes") or {}).get("timestamp") or 0),
    }


def get_prices(ha, now: pd.Timestamp) -> pd.Series:
    """Tibber prices from yesterday 00:00 to the day after tomorrow, per 15 min (UTC)."""
    day = now.tz_convert("Europe/Amsterdam").normalize()
    try:
        res = ha.call({"type": "call_service", "domain": "tibber", "service": "get_prices",
                       "service_data": {"start": (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d 00:00:00"),
                                        "end": (day + pd.Timedelta(days=2)).strftime("%Y-%m-%d 00:00:00")},
                       "return_response": True}) or {}
    except Exception as exc:
        log.warning("tibber.get_prices: %s", exc)
        return pd.Series(dtype=float)
    resp = res.get("response", res)
    homes = (resp or {}).get("prices") or {}
    rows = next(iter(homes.values()), []) if homes else []
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series([float(r["price"]) for r in rows],
                  index=pd.to_datetime([r["start_time"] for r in rows], utc=True)).sort_index()
    step = (s.index[1] - s.index[0]) if len(s) > 1 else pd.Timedelta(hours=1)
    if step > SLOT:   # hourly prices → repeat per quarter
        idx = pd.date_range(s.index[0], s.index[-1] + step - SLOT, freq="15min", tz="UTC")
        s = s.reindex(idx, method="ffill")
    return s


def price_path(idx: pd.DatetimeIndex, known: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Price per slot; unknown slots: same time yesterday + 0.02, 2 days ago + 0.03, else mean + 0.05."""
    p = known.reindex(idx).to_numpy()
    isknown = ~np.isnan(p)
    fallback = (float(known.mean()) + 0.05) if not known.empty else 0.30
    k1 = known.reindex(idx - pd.Timedelta(days=1)).to_numpy() + 0.02
    k2 = known.reindex(idx - pd.Timedelta(days=2)).to_numpy() + 0.03
    est = np.where(~np.isnan(k1), k1, np.where(~np.isnan(k2), k2, fallback))
    return np.where(isknown, p, est), isknown


def plan_ev(now: pd.Timestamp, inp: dict, prices: pd.DataFrame | None, house: pd.DataFrame | None,
            solar: pd.DataFrame | None, grid_limit_a: float = 23.0) -> dict:
    guest = inp["session"] == "guest"
    soc, cap, target = inp["soc"], inp["cap"], inp["target"]
    needed = 0.0 if guest else (max((target - soc) / 100 * cap / EFF, 0.0) if soc >= 0 else 0.0)

    # deadline: ready-by, rolled forward by whole days if it has passed
    now_ts = now.timestamp()
    tz_now = now.tz_convert("Europe/Amsterdam")
    raw = inp["ready_ts"] if inp["ready_ts"] > 0 else (tz_now.normalize() + pd.Timedelta(hours=8)).timestamp()
    roll = int((now_ts - raw) // 86400) + 1 if raw <= now_ts else 0
    dl_ts = raw + roll * 86400
    start = now.floor("15min")
    n = max(0, math.ceil((dl_ts - start.timestamp()) / 900))
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC") if n else pd.DatetimeIndex([], tz="UTC")

    phases = inp["phases"]
    max_kw = inp["max_a"] * V * phases / 1000
    one_p = inp["auto_phase"] and phases == 3
    min_w = 6 * V * (1 if one_p else phases)
    max_1p_w = inp["max_a"] * V
    markup = inp["markup"]
    limit_kw = grid_limit_a * V * 3 / 1000

    # prices: Tibber where known, stroomvoorspeller.nl forecast beyond (see prices.py)
    if n and prices is not None and not prices.empty:
        pr = prices.reindex(idx)
        price = pr["p50"].ffill().fillna(0.30).to_numpy()
        known = pr["known"].fillna(False).astype(bool).to_numpy() if "known" in pr else np.zeros(n, bool)
    else:
        price, known = np.full(n, 0.30), np.zeros(n, bool)
    h50 = house["p50"].reindex(idx).fillna(0.1).to_numpy() * 4 if house is not None and n else np.full(n, 0.4)
    h90 = house["p90"].reindex(idx).fillna(0.2).to_numpy() * 4 if house is not None and n else np.full(n, 0.8)
    scol = "p10" if inp["conservative"] else "p50"
    sol = solar[scol].reindex(idx).fillna(0).to_numpy() * 4 if solar is not None and n else np.zeros(n)

    chunks = []
    for i, t in enumerate(idx):
        slot_end = min(t.timestamp() + 900, dl_ts)
        frac = (slot_end - max(t.timestamp(), now_ts)) / 900
        if frac <= 0:
            continue
        cap_kw = max(0.0, min(max_kw, limit_kw - h90[i]))          # stay under the connection limit
        slot_max = cap_kw * 0.25 * frac
        surplus_w = (sol[i] - h50[i]) * 1000
        min_kwh = min_w / 1000 * 0.25 * frac
        first = 0.0
        if surplus_w >= min_w:
            usable = max_1p_w if (one_p and max_1p_w < surplus_w < 6 * V * phases) else surplus_w
            first = min(usable / 1000 * 0.25 * frac, slot_max)
            chunks.append((price[i] - markup, i, "solar", first, first))
        elif surplus_w > 100 and slot_max >= min_kwh:
            s_kwh = surplus_w / 1000 * 0.25 * frac
            first = min_kwh
            chunks.append((price[i] - markup * s_kwh / min_kwh, i, "blend", first, s_kwh))
        if slot_max - first > 0.02 and cap_kw * 1000 >= min_w:
            chunks.append((price[i], i, "grid", slot_max - first, 0.0))

    left, cost, thr = needed, 0.0, -9.0
    sel = []
    for c, i, src, kwh, skwh in sorted(chunks, key=lambda x: x[0]):
        if left <= 0.001:
            break
        take = min(kwh, left)
        left -= take
        cost += take * float(c)
        thr = c
        sel.append({"ts": idx[i].isoformat(), "time": idx[i].tz_convert("Europe/Amsterdam").strftime("%a %H:%M"),
                    "src": src, "kwh": round(take, 2), "solar_kwh": round(skwh * take / kwh, 2) if kwh else 0,
                    "price": round(float(c), 3), "known": bool(known[i])})
    sel.sort(key=lambda r: r["ts"])

    cur = [r for r in sel if r["ts"] == start.isoformat()]
    if guest:
        state = "guest"
    elif soc < 0:
        state = "no_soc"
    elif needed <= 0.05:
        state = "done"
    elif left > 0.1:
        state = "rush"
    elif any(r["src"] == "grid" for r in cur):
        state = "grid"
    elif any(r["src"] == "blend" for r in cur):
        state = "blend"
    elif cur:
        state = "solar"
    else:
        state = "wait"
    grid_sel = [r for r in sel if r["src"] == "grid"]
    ev_kw = np.zeros(n)
    pos = {t.isoformat(): k for k, t in enumerate(idx)}
    for r in sel:
        ev_kw[pos[r["ts"]]] += r["kwh"] * 4
    solar_kwh = sum(r["solar_kwh"] for r in sel)
    total_kwh = sum(r["kwh"] for r in sel)
    return {
        "state": state,
        "needed_kwh": round(needed, 2),
        "deadline": datetime.fromtimestamp(dl_ts, tz=timezone.utc).isoformat(),
        "deadline_rolled": roll > 0,
        "solar_kwh": round(solar_kwh, 2),
        "grid_kwh": round(total_kwh - solar_kwh, 2),
        "threshold_price": round(float(thr), 3),
        "shortfall_kwh": round(max(left, 0), 2),
        "est_cost_eur": round(float(cost), 2),
        "next_grid_slot": grid_sel[0]["time"] if grid_sel else "none",
        "uses_estimated_prices": any(not r["known"] for r in sel),
        "price_slots": int(known.sum()) if n else 0,
        "plan_slots": len(sel),
        "start": start.isoformat(),
        "step_min": 15,
        "ev_kw": [round(float(x), 2) for x in ev_kw],
        "plan": sel,
    }
