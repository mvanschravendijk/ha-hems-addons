"""Washer and dryer: known runs from the Miele integration on top of the pattern model.

Learned from history (per appliance, from its energy counter):
  - typical run: kWh, duration and the shape of the power over the run
  - dryer after washer: how often a dryer run starts within 4 h after a washer
    run ends, and the usual gap
At forecast time (from the Miele entities):
  - running: the rest of the run, from the remaining time
  - programmed / waiting to start: the whole run at the start time
  - dryer expected after a running/programmed washer
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
SLOT = pd.Timedelta(minutes=15)
BINS = 12
RUNNING = {"in_use", "running", "pause", "rinse_hold", "on"}
PLANNED = {"programmed", "waiting_to_start"}


@dataclass
class RunModel:
    kwh: float = 1.0
    slots: int = 8
    shape: list = field(default_factory=lambda: [1 / BINS] * BINS)   # share of the energy per 1/12 of the run
    n_runs: int = 0


@dataclass
class MieleParams:
    washer: RunModel = field(default_factory=RunModel)
    dryer: RunModel = field(default_factory=lambda: RunModel(kwh=1.5, slots=8))
    p_dryer_after: float = 0.0
    gap_slots: int = 2
    n_pairs: int = 0


def detect_runs(e: pd.Series, min_kwh: float = 0.01, max_gap: int = 6) -> list[pd.Series]:
    """Runs = slots with energy, allowing pauses (≤ max_gap slots, 1.5 h) inside a run: the Miele
    energy counter is a cloud value that updates in steps, with gaps in the middle of a program."""
    on = (e.fillna(0) > min_kwh).to_numpy()
    runs, start, last = [], None, None
    for i, v in enumerate(on):
        if v:
            if start is None:
                start = i
            last = i
        elif start is not None and i - last > max_gap:
            runs.append(e.iloc[start:last + 1].fillna(0))
            start = None
    if start is not None:
        runs.append(e.iloc[start:last + 1].fillna(0))
    return [r for r in runs if r.sum() > 0.15]


def learn_run(e: pd.Series, days: int = 90) -> RunModel:
    m = RunModel()
    e = e[e.index >= e.index.max() - pd.Timedelta(days=days)] if not e.empty else e
    runs = detect_runs(e)
    if len(runs) < 3:
        return m
    shapes = []
    for r in runs:
        x = np.linspace(0, 1, len(r) + 1)
        cum = np.concatenate([[0], np.cumsum(r.to_numpy())]) / r.sum()
        shapes.append(np.diff(np.interp(np.linspace(0, 1, BINS + 1), x, cum)))
    m.kwh = float(np.median([r.sum() for r in runs]))
    m.slots = int(np.median([len(r) for r in runs]))
    m.shape = [round(float(v), 4) for v in np.mean(shapes, axis=0)]
    m.n_runs = len(runs)
    return m


def learn(washer: pd.Series, dryer: pd.Series) -> MieleParams:
    p = MieleParams(washer=learn_run(washer), dryer=learn_run(dryer))
    wr, dr = detect_runs(washer), detect_runs(dryer)
    if len(wr) >= 3:
        d_starts = np.array([r.index[0].value for r in dr], dtype=np.int64)
        gaps = []
        for r in wr:
            end = r.index[-1].value
            later = d_starts[(d_starts > end) & (d_starts <= end + 4 * 3600 * 10**9)]
            if len(later):
                gaps.append((later.min() - end) / (900 * 10**9))
        p.p_dryer_after = round(len(gaps) / len(wr), 2)
        p.gap_slots = int(np.median(gaps)) if gaps else 2
        p.n_pairs = len(gaps)
    return p


def _profile(m: RunModel, n_slots: int, kwh: float, from_frac: float = 0.0) -> np.ndarray:
    """kWh per slot for a run of n_slots, starting at fraction `from_frac` of the run."""
    n_slots = max(1, n_slots)
    cum = np.concatenate([[0], np.cumsum(m.shape)])
    edges = np.linspace(from_frac, 1, n_slots + 1)
    share = np.diff(np.interp(edges, np.linspace(0, 1, BINS + 1), cum))
    return share * kwh


# ---------------- reading the Miele entities ----------------
def _duration_slots(st: dict | None) -> int | None:
    if not st:
        return None
    try:
        v = float(st["state"])
    except (TypeError, ValueError):
        return None
    unit = (st.get("attributes") or {}).get("unit_of_measurement", "min")
    minutes = v * 60 if unit in ("h", "hours") else v / 60 if unit in ("s",) else v
    return max(0, int(round(minutes / 15)))


def _timestamp(st: dict | None) -> pd.Timestamp | None:
    if not st or st.get("state") in (None, "unknown", "unavailable", ""):
        return None
    try:
        return pd.Timestamp(st["state"]).tz_convert("UTC")
    except Exception:
        return None


def read_state(ha, base: str) -> dict:
    """Status, start and remaining time of one appliance (base = status entity, e.g. sensor.wasmachine)."""
    def get(eid):
        try:
            return ha.get_state(eid)
        except Exception:
            return None
    st = get(base) or {}
    out = {"status": str(st.get("state", "")).lower()}
    out["remaining"] = _duration_slots(get(base + "_remaining_time"))
    out["elapsed"] = _duration_slots(get(base + "_elapsed_time"))
    out["start"] = _timestamp(get(base + "_start"))
    start_in = _duration_slots(get(base + "_start_in"))
    if out["start"] is None and start_in is not None:
        out["start_in"] = start_in
    out["finish"] = _timestamp(get(base + "_finish"))
    return out


def known_runs(idx: pd.DatetimeIndex, p: MieleParams, washer: dict, dryer: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Known energy per slot (p10/p50/p90) and a mask of slots where a known run
    replaces the pattern model."""
    t0 = idx[0]
    n = len(idx)
    out = {k: np.zeros(n) for k in ("p10", "p50", "p90")}
    mask = np.zeros(n, bool)

    def place(m: RunModel, start_slot: int, n_slots: int, kwh: float, from_frac: float, cols):
        prof = _profile(m, n_slots, kwh * (1 - from_frac) if from_frac else kwh, from_frac)
        for k, v in enumerate(prof):
            i = start_slot + k
            if 0 <= i < n:
                for c in cols:
                    out[c][i] += v
                mask[i] = True
        return start_slot + len(prof)

    def plan(state: dict, m: RunModel) -> int | None:
        """Place a running/planned run; return the slot where it ends (or None)."""
        s = state.get("status", "")
        if s in RUNNING:
            rem = state.get("remaining") or max(1, m.slots // 2)
            ela = state.get("elapsed")
            total = (ela + rem) if ela is not None else max(m.slots, rem)
            frac = min(0.95, max(0.0, 1 - rem / total)) if total else 0.0
            return place(m, 0, rem, m.kwh, frac, ("p10", "p50", "p90"))
        if s in PLANNED:
            if state.get("start") is not None:
                start = int(np.floor((state["start"] - t0) / SLOT))
            elif state.get("start_in") is not None:
                start = state["start_in"]
            else:
                return None
            dur = state.get("remaining") or m.slots
            return place(m, start, dur, m.kwh, 0.0, ("p10", "p50", "p90"))
        return None

    w_end = plan(washer, p.washer)
    d_end = plan(dryer, p.dryer)
    # dryer expected after the washer (only if the dryer isn't already running/planned)
    if w_end is not None and d_end is None and p.p_dryer_after > 0:
        cols = ["p90"] + (["p50"] if p.p_dryer_after >= 0.5 else []) + (["p10"] if p.p_dryer_after >= 0.9 else [])
        place(p.dryer, w_end + p.gap_slots, p.dryer.slots, p.dryer.kwh, 0.0, cols)
    return pd.DataFrame(out, index=idx), mask


def combine(pattern: pd.DataFrame, known: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Known runs replace the pattern model where they are; elsewhere the pattern stays."""
    out = pattern.copy()
    for c in ("p10", "p50", "p90"):
        out.loc[mask, c] = known.loc[mask, c]
    arr = np.sort(out[["p10", "p50", "p90"]].to_numpy(), axis=1)
    return pd.DataFrame(arr, index=out.index, columns=["p10", "p50", "p90"])
