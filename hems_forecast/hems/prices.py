"""Electricity prices: Tibber where published, stroomvoorspeller.nl forecast beyond.

Tibber (via `tibber.get_prices`) gives the all-in price per 15 min for today and,
from ~13:00, tomorrow. Beyond that the stroomvoorspeller.nl feed (CC-BY 4.0,
https://stroomvoorspeller.nl) gives an hourly model forecast of the EPEX market
price with a low/high band. Market → Tibber price: tibber ≈ a + vat · market,
with `a` (supplier markup + energy tax, incl. VAT) measured on the hours where
both the Tibber price and the day-ahead market price are known.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)
SLOT = pd.Timedelta(minutes=15)
SV_URL = "https://stroomvoorspeller.nl/data/ha-v2.json"
_cache: dict = {"t": 0.0, "data": None}


def fetch_sv(max_age_s: int = 1800) -> dict | None:
    if _cache["data"] is not None and time.monotonic() - _cache["t"] < max_age_s:
        return _cache["data"]
    try:
        r = requests.get(SV_URL, timeout=30, headers={"User-Agent": "ha-hems-addons forecaster"})
        r.raise_for_status()
        _cache.update(t=time.monotonic(), data=r.json())
    except Exception as exc:
        log.warning("stroomvoorspeller.nl: %s", exc)
    return _cache["data"]


def tibber_prices(ha, now: pd.Timestamp) -> pd.Series:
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
    return _to_q15(s)


def _to_q15(s: pd.Series) -> pd.Series:
    if len(s) < 2:
        return s
    step = s.index[1] - s.index[0]
    if step > SLOT:
        idx = pd.date_range(s.index[0], s.index[-1] + step - SLOT, freq="15min", tz="UTC")
        s = s.reindex(idx, method="ffill")
    return s


def _sv_series(sv: dict, key: str, field: str) -> pd.Series:
    rows = sv.get(key) or []
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series([float(r[field]) if r.get(field) is not None else np.nan for r in rows],
                  index=pd.to_datetime([r["start"] for r in rows], utc=True)).sort_index()
    return _to_q15(s)


def build(idx: pd.DatetimeIndex, tibber: pd.Series, sv: dict | None) -> tuple[pd.DataFrame, dict]:
    """Price per slot (p10/p50/p90, EUR/kWh all-in) and info. Known Tibber slots: p10 = p50 = p90."""
    known = tibber.reindex(idx)
    p50 = known.to_numpy().copy()
    p10, p90 = p50.copy(), p50.copy()
    info = {"source_known": "tibber", "known_slots": int(known.notna().sum())}

    if sv:
        vat = float((sv.get("tax") or {}).get("vat_factor", 1.21))
        da = _sv_series(sv, "day_ahead", "market")
        both = pd.concat([tibber.rename("t"), da.rename("m")], axis=1).dropna()
        if len(both) >= 8:
            a = float(np.median(both.t - vat * both.m))
            info["offset_source"] = f"measured on {len(both)} slots"
        else:
            tax = sv.get("tax") or {}
            a = (float(tax.get("average_markup_per_kwh", 0.02)) + float(tax.get("energy_tax_per_kwh", 0.09))) * vat
            info["offset_source"] = "feed tax + average markup"
        info["offset_eur"] = round(a, 4)
        info["vat"] = vat
        fm = _sv_series(sv, "forecast", "market").reindex(idx).to_numpy()
        fl = _sv_series(sv, "forecast", "low").reindex(idx).to_numpy()
        fh = _sv_series(sv, "forecast", "high").reindex(idx).to_numpy()
        dm = da.reindex(idx).to_numpy()           # day-ahead market published but not (yet) in Tibber
        gap = np.isnan(p50)
        use_da = gap & ~np.isnan(dm)
        p50[use_da] = p10[use_da] = p90[use_da] = a + vat * dm[use_da]
        gap = np.isnan(p50)
        use_f = gap & ~np.isnan(fm)
        p50[use_f] = a + vat * fm[use_f]
        p10[use_f] = a + vat * np.where(np.isnan(fl[use_f]), fm[use_f], fl[use_f])
        p90[use_f] = a + vat * np.where(np.isnan(fh[use_f]), fm[use_f], fh[use_f])
        info["forecast_slots"] = int(use_f.sum())
        info["model"] = (sv.get("forecast_info") or {}).get("model_version")

    # anything still unknown: same time yesterday + 0.02 (old method)
    gap = np.isnan(p50)
    if gap.any():
        y1 = tibber.reindex(idx - pd.Timedelta(days=1)).to_numpy() + 0.02
        fallback = float(tibber.mean()) + 0.05 if not tibber.empty else 0.30
        est = np.where(np.isnan(y1), fallback, y1)
        p10[gap] = p50[gap] = p90[gap] = est[gap]
        info["fallback_slots"] = int(gap.sum())
    arr = np.sort(np.column_stack([p10, p50, p90]), axis=1)
    df = pd.DataFrame(arr, index=idx, columns=["p10", "p50", "p90"])
    df["known"] = known.notna().to_numpy()
    return df, info
