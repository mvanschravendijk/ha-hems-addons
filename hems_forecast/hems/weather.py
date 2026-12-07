"""Open-Meteo weather: archived forecasts for training (same kind of data
as at prediction time) and the live forecast. Stored hourly, served as a
15-minute frame."""
from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd
import requests

from .store import Store

log = logging.getLogger(__name__)
VARS = "temperature_2m,shortwave_radiation,wind_speed_10m,cloud_cover"
RENAME = {"temperature_2m": "temp", "shortwave_radiation": "rad",
          "wind_speed_10m": "wind", "cloud_cover": "cloud"}
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def _get(url: str, params: dict) -> pd.DataFrame:
    r = requests.get(url, params={**params, "hourly": VARS, "timezone": "GMT"}, timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h).rename(columns=RENAME)
    df.index = pd.to_datetime(df.pop("time")).dt.tz_localize("UTC")
    return df.dropna(how="all")


def update(store: Store, lat: float, lon: float, history_days: int):
    loc = {"latitude": lat, "longitude": lon}
    today = date.today()
    start = today - timedelta(days=history_days)
    done_from = store.get_meta("weather_history_from")
    if done_from is None or date.fromisoformat(done_from) > start:
        # first run: archive of past forecasts, in chunks of ~90 days
        d = start
        while d < today - timedelta(days=2):
            d2 = min(d + timedelta(days=90), today - timedelta(days=2))
            store.put_weather(_get(HIST_URL, {**loc, "start_date": d.isoformat(), "end_date": d2.isoformat()}))
            d = d2 + timedelta(days=1)
        store.set_meta("weather_history_from", start.isoformat())
        log.info("Weather history loaded from %s", start)
    # recent past + next 3 days (overwrites the stored future)
    store.put_weather(_get(FORECAST_URL, {**loc, "past_days": 3, "forecast_days": 3}))


def q15(store: Store) -> pd.DataFrame:
    h = store.get_weather()
    if h.empty:
        return h
    # radiation is the mean over the preceding hour → centre it on the half hour
    rad = h["rad"].set_axis(h.index - pd.Timedelta(minutes=30))
    inst = h.drop(columns="rad")
    idx = pd.date_range(h.index.min(), h.index.max(), freq="15min", tz="UTC")
    out = inst.reindex(inst.index.union(idx)).interpolate("time", limit=8).reindex(idx)
    out["rad"] = rad.reindex(rad.index.union(idx)).interpolate("time", limit=8).reindex(idx).clip(lower=0)
    return out
