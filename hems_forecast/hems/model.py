"""Features and LightGBM quantile models (P10/P50/P90) per component.

All features are known at issue time for every slot up to 48 h ahead:
calendar, weather forecast, and lags of at least 2 days."""
from __future__ import annotations

import logging
import pickle
import warnings
from pathlib import Path

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

COMPONENTS = ("house", "heat_pump", "washer_dryer", "rest")
QUANTILES = (0.1, 0.5, 0.9)
# Native LightGBM API (no scikit-learn dependency).
PARAMS = dict(learning_rate=0.06, num_leaves=31, min_data_in_leaf=40, bagging_fraction=0.8,
              bagging_freq=1, feature_fraction=0.8, verbose=-1, num_threads=3)
ROUNDS = 300


def _fit(X: pd.DataFrame, y: pd.Series, alpha: float) -> lgb.Booster:
    params = {**PARAMS, "objective": "quantile", "alpha": alpha}
    return lgb.train(params, lgb.Dataset(X, label=y.to_numpy()), num_boost_round=ROUNDS)
DAY = pd.Timedelta(days=1)


def features(idx: pd.DatetimeIndex, weather: pd.DataFrame, y: pd.Series, tz: str,
             regime_dates: list[pd.Timestamp]) -> pd.DataFrame:
    loc = idx.tz_convert(tz)
    nl = holidays.country_holidays("NL", years=sorted(set(loc.year)))
    X = pd.DataFrame(index=idx)
    X["qod"] = loc.hour * 4 + loc.minute // 15
    X["dow"] = loc.dayofweek
    X["weekend"] = (loc.dayofweek >= 5).astype(int)
    X["holiday"] = np.array([d in nl for d in loc.date], dtype=int)
    doy = loc.dayofyear.to_numpy()
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    w = weather.sort_index()
    for c in ("temp", "rad", "wind", "cloud"):
        X[c] = w[c].reindex(idx).to_numpy()
    X["temp_24h"] = w["temp"].rolling("24h").mean().reindex(idx).to_numpy()
    X["temp_72h"] = w["temp"].rolling("72h").mean().reindex(idx).to_numpy()
    X["rad_24h"] = w["rad"].rolling("24h").mean().reindex(idx).to_numpy()

    lags = {d: y.reindex(idx - d * DAY).to_numpy() for d in range(2, 8)}
    X["lag_2d"] = lags[2]
    X["lag_7d"] = lags[7]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        X["lag_mean_2_7d"] = np.nanmean(np.vstack(list(lags.values())), axis=0)
    # daily level two days back (captures e.g. a week away)
    daily = y.rolling("24h").sum()
    X["day_sum_2d"] = daily.reindex(idx - 2 * DAY).to_numpy()

    X["regime"] = sum((idx >= d).astype(int) for d in regime_dates) if regime_dates else 0
    return X


class ComponentModel:
    def __init__(self, name: str):
        self.name = name
        self.models: dict[float, lgb.Booster] = {}
        self.backtest: dict = {}
        self.n_train = 0

    def fit(self, X: pd.DataFrame, y: pd.Series, holdout_days: int = 14):
        ok = y.notna() & X["temp"].notna()
        X, y = X[ok], y[ok]
        self.n_train = int(len(y))
        if len(y) < 96 * 14:
            raise ValueError(f"{self.name}: only {len(y)} training rows")
        # backtest: train without the last two weeks, score on them
        cut = y.index.max() - pd.Timedelta(days=holdout_days)
        tr, te = y.index <= cut, y.index > cut
        if te.sum() > 96 and tr.sum() > 96 * 14:
            m = _fit(X[tr], y[tr], 0.5)
            p = np.clip(m.predict(X[te]), 0, None) if self.name != "rest" else m.predict(X[te])
            yt = y[te].to_numpy()
            naive = X.loc[te, "lag_7d"].to_numpy()
            nm = ~np.isnan(naive)
            self.backtest = {
                "mae_kw": round(float(np.mean(np.abs(p - yt))) * 4, 3),
                "naive_7d_mae_kw": round(float(np.mean(np.abs(naive[nm] - yt[nm]))) * 4, 3) if nm.any() else None,
                "daily_mae_kwh": round(float(np.mean(np.abs(
                    pd.Series(p - yt, index=y.index[te]).groupby(y.index[te].floor("D")).sum()))), 2),
                "days": holdout_days,
            }
        for q in QUANTILES:
            self.models[q] = _fit(X, y, q)
        log.info("%s: trained on %d slots, backtest %s", self.name, self.n_train, self.backtest)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = np.column_stack([self.models[q].predict(X) for q in QUANTILES])
        arr.sort(axis=1)  # no crossing quantiles
        if self.name != "rest":
            arr = np.clip(arr, 0, None)
        return pd.DataFrame(arr, index=X.index, columns=["p10", "p50", "p90"])


def save(models: dict, path: Path):
    with open(path, "wb") as f:
        pickle.dump(models, f)


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:  # incompatible after an upgrade → retrain
        log.warning("could not load models (%s), retraining", exc)
        return None
