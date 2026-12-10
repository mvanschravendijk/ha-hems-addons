"""Solar forecast from the Helios Forecast integration (all installations
summed). v1 uses Helios as is; a correction model trained on the measured
production of both inverters follows once there is enough complete data."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .ha_client import HAClient

log = logging.getLogger(__name__)


def helios_forecast(ha: HAClient, idx: pd.DatetimeIndex) -> pd.DataFrame | None:
    """kWh per 15-min slot (p10/p50/p90) on `idx`, or None if Helios is unavailable."""
    try:
        entries = ha.call({"type": "config_entries/get", "domain": "helios_forecast"}) or []
    except Exception as exc:
        log.warning("Helios config entries: %s", exc)
        return None
    ids = [e["entry_id"] for e in entries if e.get("state", "loaded") == "loaded"]
    if not ids:
        return None
    parts = []
    for eid in ids:
        try:
            res = ha.call({"type": "call_service", "domain": "helios_forecast", "service": "get_forecast",
                           "service_data": {"config_entry_id": eid}, "return_response": True}) or {}
        except Exception as exc:
            log.warning("Helios %s: %s", eid, exc)
            continue
        resp = res.get("response", res)
        rows = resp.get("forecast", []) if isinstance(resp, dict) else []
        if not rows:
            continue
        df = pd.DataFrame(rows)
        t = pd.to_datetime(df["datetime"], utc=True)
        w = pd.to_numeric(df.get("watts"), errors="coerce")
        p10 = pd.to_numeric(df["p10"], errors="coerce") if "p10" in df else w
        p90 = pd.to_numeric(df["p90"], errors="coerce") if "p90" in df else w
        part = pd.DataFrame({"p10": p10.fillna(w).to_numpy(), "p50": w.to_numpy(),
                             "p90": p90.fillna(w).to_numpy()}, index=t)
        part = part.groupby(part.index.floor("15min")).mean()
        # slots without a point inside Helios' range are night → 0; beyond its range unknown
        full = part.reindex(idx)
        inside = (idx >= part.index.min()) & (idx <= part.index.max())
        full.loc[inside] = full.loc[inside].fillna(0)
        parts.append(full)
    if not parts:
        return None
    total = parts[0]
    for p in parts[1:]:
        total = total + p   # NaN where an installation has no value for the slot
    kwh = total.clip(lower=0) / 1000 / 4   # W (slot mean) → kWh per 15 min
    arr = np.sort(kwh[["p10", "p50", "p90"]].to_numpy(), axis=1)
    log.info("Helios: %d installation(s), %.1f kWh in the next 48 h", len(parts), np.nansum(arr[:, 1]))
    return pd.DataFrame(arr, index=idx, columns=["p10", "p50", "p90"])
