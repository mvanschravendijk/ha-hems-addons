"""Heat pump forecast v2 = space heating + hot-water charges + thermal disinfection.

- Space heating: LightGBM quantile model on weather, calendar and the
  recent state of the heat pump at the moment the forecast is made (last
  3 h / 24 h), with the lead time as a feature (trained by sampling lead
  times, so one model serves 0–48 h ahead).
- Hot water: simulated slot by slot from the current tank temperature:
  the tank cools by a learned rate per hour of day; a charge starts in the
  AIO cheapest block when the tank is below the boost threshold, or at any
  time below the rescue threshold (as in tapwater_boost.yaml), and heats
  to the boost target at a learned speed and kWh per kelvin.
- Thermal disinfection: the average DHW profile of recent Sunday nights,
  placed on the next Sunday night.
All parameters are learned from history, with defaults when data is thin."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import model as M

log = logging.getLogger(__name__)
SLOT = pd.Timedelta(minutes=15)
DISINF_START_OFFSET = -4      # profile window starts 1 h before Sunday 00:00 local
DISINF_SLOTS = 20             # … and covers 5 h
DISINF_START_OFFSET_EV = -2   # detected run: profile starts 30 min before the charge


@dataclass
class DhwParams:
    kwh_per_k: float = 0.18            # electricity per kelvin, measured from the bottom of the start dip
    k_per_slot: float = 2.0            # tank heating speed per 15 min after the dip
    dip_k: float = 5.0                 # sensor drop when a charge starts (mixing in the tank)
    cool_per_hour: list = field(default_factory=lambda: [0.25] * 24)   # K per 15 min, by local hour
    disinf_profile: list = field(default_factory=lambda: [0.0] * DISINF_SLOTS)  # kWh per slot
    disinf_weekday: int = 6            # weekday of the profile start (local), from the last detected run
    disinf_start_min: int = -1         # minutes after local midnight; -1 = no disinfection seen yet
    n_charges: int = 0
    n_sundays: int = 0


def _local_sunday_start(ts_local: pd.Timestamp, weekday: int) -> pd.Timestamp:
    """Most recent local midnight that starts `weekday` at or before ts."""
    d = ts_local.normalize()
    return d - pd.Timedelta(days=(d.dayofweek - weekday) % 7)


def detect_charges(dhw: pd.Series, tank: pd.Series, min_kwh: float = 0.05) -> pd.DataFrame:
    """Consecutive slots with DHW energy → one charge: start, slots, kWh, tank before/after."""
    on = dhw.fillna(0) > min_kwh
    grp = (on != on.shift()).cumsum()
    rows = []
    for _, g in dhw[on].groupby(grp[on]):
        s, e = g.index[0], g.index[-1]
        t0 = tank.get(s - SLOT, np.nan)
        seg = tank.loc[s - SLOT:e + 2 * SLOT] if not tank.empty else pd.Series(dtype=float)
        t1 = seg.max() if not seg.empty else np.nan
        early = tank.loc[s - SLOT:s + 4 * SLOT] if not tank.empty else pd.Series(dtype=float)
        tmin, rise_slots = np.nan, np.nan
        if early.notna().any() and seg.notna().any():
            tmin = early.min()
            after = seg.loc[early.idxmin():]
            reached = after[after >= t1 - 0.3]
            if not reached.empty:
                rise_slots = max(1, int((reached.index[0] - early.idxmin()) / SLOT))
        rows.append({"start": s, "slots": len(g), "kwh": float(g.sum()), "t0": t0, "t1": t1,
                     "tmin": tmin, "rise_slots": rise_slots})
    return pd.DataFrame(rows)


def learn_dhw(act: pd.DataFrame, tz: str, since: pd.Timestamp | None, hot_c: float = 61.0) -> DhwParams:
    p = DhwParams()
    dhw, tank = act["hp_dhw"], act["tank_temp"]
    if dhw.notna().sum() < 96 * 7:
        return p
    loc = act.index.tz_convert(tz)
    ch_all = detect_charges(dhw, tank)

    # --- thermal disinfection: charges that take the tank above 61 °C (boosts stop at 57.5, disinfection goes to 65) ---
    disinf = pd.Series(False, index=act.index)
    if not ch_all.empty and tank.notna().any():
        hot = ch_all[ch_all.t1 >= hot_c].sort_values("start")
        profiles = []
        for _, ev in hot.tail(8).iterrows():
            start = ev.start + DISINF_START_OFFSET_EV * SLOT
            win = dhw.reindex(pd.date_range(start, periods=DISINF_SLOTS, freq="15min", tz="UTC")).fillna(0)
            profiles.append(win.to_numpy())
            disinf.loc[start:start + DISINF_SLOTS * SLOT] = True
        if profiles:
            p.disinf_profile = [round(float(x), 4) for x in np.mean(profiles, axis=0)]
            p.n_sundays = len(profiles)
            last = (hot.start.iloc[-1] + DISINF_START_OFFSET_EV * SLOT).tz_convert(tz)
            p.disinf_weekday = int(last.dayofweek)
            p.disinf_start_min = int(last.hour * 60 + last.minute)
        else:
            p.disinf_profile = [0.0] * DISINF_SLOTS

    # --- normal charges (current regime only, if enough) ---
    ch = detect_charges(dhw.where(~disinf), tank)
    if not ch.empty and since is not None and (ch.start >= since).sum() >= 3:
        ch = ch[ch.start >= since]
    ch = ch.dropna()
    ch = ch[(ch.t1 - ch.t0) > 3]
    if len(ch) >= 3:
        # the tank sensor drops a few K when a charge starts (mixing); the real
        # heating runs from that minimum up to the top
        dip = (ch.t0 - ch.tmin).clip(lower=0)
        dT = (ch.t1 - ch.tmin).where(lambda x: x > 1)
        p.dip_k = float(np.clip(dip.median(), 0, 10))
        p.kwh_per_k = float(np.clip((ch.kwh / dT).median(), 0.05, 0.6))
        p.k_per_slot = float(np.clip((dT / ch.rise_slots).median(), 0.5, 6.0))
        p.n_charges = int(len(ch))

    # --- cooling per local hour: tank drop in slots without charging (last 30 days) ---
    hour = loc.hour
    recent = act.index >= act.index[-1] - pd.Timedelta(days=30)
    quiet = (dhw.fillna(0) < 0.01) & (dhw.shift(1).fillna(0) < 0.01) & (dhw.shift(-1).fillna(0) < 0.01) & ~disinf
    drop = (-tank.diff()).where(quiet & recent)
    by_h = drop.groupby(hour).mean()
    if drop.notna().sum() > 96 * 3:
        glob = float(drop.mean())
        p.cool_per_hour = [round(float(np.clip(by_h.get(h, glob), 0, 3)), 3) if not np.isnan(by_h.get(h, glob))
                           else round(glob, 3) for h in range(24)]
    return p


def simulate_dhw(idx: pd.DatetimeIndex, tank_now: float, blocks: list[tuple[pd.Timestamp, pd.Timestamp]],
                 p: DhwParams, tz: str, boost_below: float, rescue_below: float, target: float,
                 charging_now: bool = False) -> pd.Series:
    """kWh per slot for hot water over idx (charges + disinfection).
    `charging_now`: a charge is running at issue time → it first finishes to the target."""
    e = np.zeros(len(idx))
    T = tank_now if not np.isnan(tank_now) else target - 5
    left = 0                      # slots left in the current charge
    per_slot = 0.0
    rise = 0.0
    if charging_now and T < target - 0.5:
        heat_k = target - T
        left = max(1, int(np.ceil(heat_k / p.k_per_slot)))
        per_slot = heat_k * p.kwh_per_k / left
        rise = heat_k / left
    loc = idx.tz_convert(tz)
    for i, (t, tl) in enumerate(zip(idx, loc)):
        # disinfection window (weekly, at the time of the last detected run)?
        if p.disinf_start_min >= 0:
            d0 = tl.normalize() - pd.Timedelta(days=(tl.dayofweek - p.disinf_weekday) % 7)
            w0 = d0 + pd.Timedelta(minutes=p.disinf_start_min)
            if w0 > tl:
                w0 -= pd.Timedelta(days=7)
            off = int((tl - w0) / SLOT)
            if 0 <= off < DISINF_SLOTS:
                e[i] = p.disinf_profile[off]
                left = 0
                if off == DISINF_SLOTS - 1:
                    T = 62.0
                continue
        if left > 0:
            e[i] = per_slot
            T = min(target, T + rise)
            left -= 1
            continue
        T -= p.cool_per_hour[tl.hour]
        in_block = any(b0 <= t < b1 for b0, b1 in blocks)
        if (in_block and T < boost_below) or T < rescue_below:
            bottom = T - p.dip_k                       # sensor dips when the charge starts
            heat_k = max(target - bottom, 0.5)
            n = 1 + int(np.ceil(heat_k / p.k_per_slot))  # one slot for the dip, then the rise
            per_slot = heat_k * p.kwh_per_k / n
            rise = heat_k / (n - 1)
            e[i] = per_slot
            T = bottom
            left = n - 1
    return pd.Series(e, index=idx)


def blocks_from_state(state: dict | None, idx: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """AIO cheapest blocks (attribute `list`); days beyond it get the last known
    block repeated at the same local time (prices for that day are unknown)."""
    blocks = []
    for b in ((state or {}).get("attributes", {}) or {}).get("list", []) or []:
        try:
            blocks.append((pd.Timestamp(b["start"]).tz_convert("UTC"), pd.Timestamp(b["end"]).tz_convert("UTC")))
        except Exception:
            pass
    if blocks:
        b0, b1 = max(blocks)
        while b1 + pd.Timedelta(days=1) <= idx[-1] + pd.Timedelta(days=1):
            b0, b1 = b0 + pd.Timedelta(days=1), b1 + pd.Timedelta(days=1)
            blocks.append((b0, b1))
    return blocks


def heating_features(idx: pd.DatetimeIndex, issue: pd.DatetimeIndex, weather: pd.DataFrame, y: pd.Series,
                     tz: str, regimes) -> pd.DataFrame:
    X = M.features(idx, weather, y, tz, regimes)
    X["lead_h"] = ((idx - issue) / pd.Timedelta(hours=1)).to_numpy()
    r3 = y.rolling("3h", min_periods=8).mean()
    r24 = y.rolling("24h", min_periods=64).mean()
    X["recent_3h"] = r3.reindex(issue - SLOT).to_numpy()
    X["recent_24h"] = r24.reindex(issue - SLOT).to_numpy()
    X["temp_issue"] = weather["temp"].reindex(issue).to_numpy()
    return X


class HeatPumpModel:
    def __init__(self, boost_below=52.0, rescue_below=50.0, target=57.5):
        self.heating = M.ComponentModel("hp_heating")
        self.dhw = DhwParams()
        self.boost_below, self.rescue_below, self.target = boost_below, rescue_below, target
        self.n_train = 0
        self.backtest: dict = {}

    def fit(self, act: pd.DataFrame, weather: pd.DataFrame, tz: str, regimes, rng_seed: int = 1):
        y = act["hp_heating"]
        rng = np.random.default_rng(rng_seed)
        Xs, ys = [], []
        for k in range(2):   # two random lead times per slot; +k seconds keeps the index unique
            lead = rng.integers(0, 192, len(y)) * SLOT
            issue = (act.index - lead)
            Xk = heating_features(act.index, pd.DatetimeIndex(issue), weather, y, tz, regimes)
            shift = pd.Timedelta(seconds=k)
            Xs.append(Xk.set_axis(act.index + shift))
            ys.append(y.set_axis(act.index + shift))
        X = pd.concat(Xs)
        yy = pd.concat(ys)
        order = np.argsort(X.index.values, kind="stable")   # backtest split needs time order
        self.heating.fit(X.iloc[order], yy.iloc[order])
        since = max(regimes) if regimes else None
        self.dhw = learn_dhw(act, tz, since)
        self.n_train = self.heating.n_train
        self.backtest = {"heating": self.heating.backtest, "dhw": {
            "kwh_per_k": round(self.dhw.kwh_per_k, 3), "k_per_15min": round(self.dhw.k_per_slot, 2),
            "start_dip_k": round(self.dhw.dip_k, 1),
            "charges": self.dhw.n_charges, "disinfections": self.dhw.n_sundays,
            "disinfection_at": (["ma", "di", "wo", "do", "vr", "za", "zo"][self.dhw.disinf_weekday]
                                + f" {self.dhw.disinf_start_min // 60:02d}:{self.dhw.disinf_start_min % 60:02d}"
                                if self.dhw.disinf_start_min >= 0 else None),
            "disinfection_kwh": round(sum(self.dhw.disinf_profile), 2),
            "cooling_k_per_day": round(sum(self.dhw.cool_per_hour) * 4, 1)}}
        log.info("heat pump: %s", self.backtest)

    def forecast(self, now: pd.Timestamp, idx: pd.DatetimeIndex, weather: pd.DataFrame, hist: pd.DataFrame,
                 tz: str, regimes, tank_now: float, blocks) -> dict[str, pd.DataFrame]:
        issue = pd.DatetimeIndex([idx[0]] * len(idx))
        X = heating_features(idx, issue, weather, hist["hp_heating"], tz, regimes)
        heat = self.heating.predict(X)
        # is a charge running right now? (energy in the last complete slots, or the tank rising)
        recent = hist["hp_dhw"].dropna().iloc[-2:]
        tank = hist["tank_temp"].dropna()
        rising = len(tank) >= 2 and tank.iloc[-1] - tank.iloc[-2] > 0.3
        charging_now = bool((not recent.empty and recent.max() > 0.05) or rising)
        dhw = simulate_dhw(idx, tank_now, blocks, self.dhw, tz, self.boost_below, self.rescue_below, self.target,
                           charging_now)
        dhw_df = pd.DataFrame({"p10": dhw, "p50": dhw, "p90": dhw})
        total = heat.add(dhw_df)
        return {"heat_pump": total, "hp_heating": heat, "hp_dhw": dhw_df}
