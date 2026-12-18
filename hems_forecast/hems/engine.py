"""Training, the 15-minute forecast cycle, freezing and scoring."""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from . import model as M
from . import weather
from .data import Sources, component_actuals
from . import miele as MI
from . import prices as PR
from .heatpump import HeatPumpModel, blocks_from_state
from .store import HORIZONS_H, Store

log = logging.getLogger(__name__)
LEVELS = {"tank_temp": "°C", "price": "EUR/kWh"}   # components that are levels, not energy per slot
SLOTS = 196  # 49 h stored, so a 48-h-ahead value exists for every slot
PUBLISH = 192  # 48 h published


def _conv(v, scale):
    return [None if (x is None or (isinstance(x, float) and math.isnan(x))) else round(float(x) * scale, 3)
            for x in v]


def _kw(v):
    """kWh per 15 min → kW, rounded, NaN → None (valid JSON)."""
    return [None if (x is None or (isinstance(x, float) and math.isnan(x))) else round(float(x) * 4, 3)
            for x in v]


def _scale_band(df: pd.DataFrame, s: float) -> pd.DataFrame:
    """Widen the P10–P90 band around P50 by factor s (calibration)."""
    if s == 1.0 or df.empty:
        return df
    out = df.copy()
    out["p10"] = df.p50 - s * (df.p50 - df.p10)   # other columns (e.g. "known") are kept
    out["p90"] = df.p50 + s * (df.p90 - df.p50)
    return out


class Engine:
    def __init__(self, store: Store, src: Sources, tz: str, regime_dates: list[str], history_days: int,
                 model_path, solar_incomplete_until: str = "", dhw_rules: tuple = (52.0, 50.0, 57.5),
                 cheapest_sensor: str = ""):
        self.store, self.src, self.tz = store, src, tz
        self.regimes = [pd.Timestamp(d).tz_convert("UTC") for d in regime_dates]
        self.history_days = history_days
        self.model_path = model_path
        self.dhw_rules = dhw_rules
        self.dhw_target = dhw_rules[2]
        self.dhw_hysteresis = dhw_rules[2] - dhw_rules[0] - 0.5
        self.hysteresis_entity = ""
        self.cheapest_sensor = cheapest_sensor
        self.solar_incomplete_until = (pd.Timestamp(solar_incomplete_until).tz_convert("UTC")
                                       if solar_incomplete_until else None)
        self.models: dict[str, M.ComponentModel] = M.load(model_path) or {}

    def refresh_hysteresis(self, ha):
        """Read the DHW hysteresis from the heat pump entity (if found) and update the rules."""
        if ha is None or not self.hysteresis_entity:
            return
        try:
            v = float(ha.get_state(self.hysteresis_entity)["state"])
        except Exception:
            return
        if 0.5 <= v <= 15:
            self.dhw_hysteresis = v
            self.dhw_rules = (self.dhw_target - v - 0.5, self.dhw_rules[1], self.dhw_target)

    def actuals(self, now: pd.Timestamp, days: float) -> pd.DataFrame:
        return component_actuals(self.store, self.src, now - pd.Timedelta(days=days), now)

    # ---------------- training ----------------
    def train(self, now: pd.Timestamp) -> dict:
        act = self.actuals(now, self.history_days)
        w = weather.q15(self.store)
        masked = 0
        if self.solar_incomplete_until is not None:
            # Before this date not every inverter was measured: in slots with sun the
            # house/rest load is too low. Leave those slots out (no estimates).
            bad = (act.index < self.solar_incomplete_until) & (act["solar"] > 0.005)
            act.loc[bad, ["house", "rest"]] = np.nan
            masked = int(bad.sum())
            log.info("left out %d sunny slots before %s for house/rest", masked, self.solar_incomplete_until)
        trained = {}
        for c in M.COMPONENTS:
            if c == "heat_pump" and self.src.heat_pump_dhw and act["hp_dhw"].notna().sum() > 96 * 14:
                hp = HeatPumpModel(*self.dhw_rules)
                try:
                    hp.fit(act, w, self.tz, self.regimes)
                    trained[c] = hp
                    continue
                except ValueError as exc:
                    log.warning("heat pump v2 failed (%s), using the generic model", exc)
            y = act[c]
            try:
                if c in ("house", "rest"):
                    cm = M.StatefulModel(c)
                    cm.fit_series(y, w, self.tz, self.regimes, act["n_home"])
                else:
                    X = M.features(act.index, w, y, self.tz, self.regimes)
                    cm = M.ComponentModel(c)
                    cm.fit(X, y)
                    if c == "washer_dryer":
                        cm.miele = MI.learn(act["washer"], act["dryer"])
                        cm.backtest["runs"] = {
                            "washer": {"runs": cm.miele.washer.n_runs, "kwh": round(cm.miele.washer.kwh, 2),
                                       "hours": round(cm.miele.washer.slots / 4, 1)},
                            "dryer": {"runs": cm.miele.dryer.n_runs, "kwh": round(cm.miele.dryer.kwh, 2),
                                      "hours": round(cm.miele.dryer.slots / 4, 1)},
                            "dryer_after_washer": cm.miele.p_dryer_after,
                            "gap_hours": round(cm.miele.gap_slots / 4, 2)}
            except ValueError as exc:
                log.warning("skip %s: %s", c, exc)
                continue
            trained[c] = cm
        if trained:
            self.models = trained
            M.save(self.models, self.model_path)
        summary = {c: {"rows": m.n_train, **m.backtest} for c, m in self.models.items()}
        result = {"at": now.isoformat(), "models": summary, "solar_incomplete_slots_left_out": masked}
        self.store.set_meta("last_train", result)
        return result

    # ---------------- forecast cycle ----------------
    def forecast(self, now: pd.Timestamp, ha=None) -> dict[str, pd.DataFrame]:
        self.refresh_hysteresis(ha)
        issue = now.floor("15min")
        idx = pd.date_range(issue, periods=SLOTS, freq="15min", tz="UTC")
        hist = self.actuals(now, 10)
        w = weather.q15(self.store)
        out = {}
        for c, cm in self.models.items():
            if isinstance(cm, HeatPumpModel):
                # rules from the current options (no retrain needed when they change)
                cm.boost_below, cm.rescue_below, cm.target = self.dhw_rules
                tank = hist["tank_temp"].dropna()
                tank_now = float(tank.iloc[-1]) if not tank.empty else float("nan")
                state = None
                if ha is not None and self.cheapest_sensor:
                    try:
                        state = ha.get_state(self.cheapest_sensor)
                    except Exception as exc:
                        log.warning("cheapest block sensor: %s", exc)
                if ha is not None and self.src.dhw_tank_temp:
                    try:
                        st = ha.get_state(self.src.dhw_tank_temp)
                        tank_now = float(st["state"])
                    except Exception:
                        pass
                res = cm.forecast(now, idx, w, hist, self.tz, self.regimes, tank_now,
                                  blocks_from_state(state, idx))
                for k, fc in res.items():
                    self.store.put_forecast(int(issue.timestamp()), k, fc)
                    out[k] = fc
                continue
            y = hist[c]
            if isinstance(cm, M.StatefulModel):
                fc = cm.forecast(idx, w, y, self.tz, self.regimes, hist["n_home"])
            else:
                fc = cm.predict(M.features(idx, w, y, self.tz, self.regimes))
                if c == "washer_dryer" and getattr(cm, "miele", None) is not None and ha is not None:
                    try:
                        ws = MI.read_state(ha, self.src.washer_device) if self.src.washer_device else {}
                        ds = MI.read_state(ha, self.src.dryer_device) if self.src.dryer_device else {}
                        known, mask = MI.known_runs(idx, cm.miele, ws, ds)
                        if mask.any():
                            fc = MI.combine(fc, known, mask)
                            log.info("Miele: known runs (washer %s, dryer %s), %.2f kWh",
                                     ws.get("status"), ds.get("status"), known.p50.sum())
                    except Exception as exc:
                        log.warning("Miele runs: %s", exc)
            self.store.put_forecast(int(issue.timestamp()), c, fc)
            out[c] = fc
        if ha is not None:
            try:
                tib = PR.tibber_prices(ha, now)
                if not tib.empty:
                    self.store.put_stats("q15", {"price:tibber": list(zip(tib.index, tib.values))})
                hist_p = self.store.get_stats("price:tibber", "q15", int((now - pd.Timedelta(days=3)).timestamp()))
                pdf, self.price_info = PR.build(idx, hist_p if not hist_p.empty else tib, PR.fetch_sv())
                self.store.put_forecast(int(issue.timestamp()), "price", pdf[["p10", "p50", "p90"]])
                out["price"] = pdf
            except Exception as exc:
                log.warning("price forecast: %s", exc)
            from .solar import helios_forecast
            fc = helios_forecast(ha, idx)
            if fc is not None:
                self.store.put_forecast(int(issue.timestamp()), "solar", fc)
                out["solar"] = fc
        return out

    def band_factor(self, now: pd.Timestamp, component: str, act: pd.DataFrame) -> float:
        """Factor that makes the P10–P90 band of past forecasts (24 h ahead, last 14 days)
        contain ~80 % of what was measured. 1 = band was right; > 1 = band was too narrow."""
        end = now.floor("15min")
        hs = self.store.horizon_series(component, int((end - pd.Timedelta(days=14)).timestamp()),
                                       int(end.timestamp()), 24)
        if hs.empty or component not in act:
            return 1.0
        j = hs.join(act[component].rename("y"), how="inner").dropna()
        lo, hi = (j.p50 - j.p10), (j.p90 - j.p50)
        need = np.where(j.y < j.p50, (j.p50 - j.y) / lo.where(lo > 1e-6),
                        np.where(j.y > j.p50, (j.y - j.p50) / hi.where(hi > 1e-6), 0.0))
        need = need[~np.isnan(need)]
        if len(need) < 96:
            return 1.0
        return float(np.clip(np.quantile(need, 0.8), 0.5, 5.0))   # < 1 narrows a band that was too wide

    def score(self, now: pd.Timestamp, component: str, act: pd.DataFrame, band: float = 1.0) -> dict:
        """Horizon-shifted forecasts for the last 48 h (dashboard) and
        error metrics over the last 7 days."""
        end = now.floor("15min")
        s7, s2 = end - pd.Timedelta(days=7), end - pd.Timedelta(days=2)
        y = act[component]
        res = {"series": {}, "mae": {}, "coverage": {}}
        idx2 = pd.date_range(s2, end, freq="15min", tz="UTC", inclusive="left")
        for h in HORIZONS_H:
            hs = self.store.horizon_series(component, int(s7.timestamp()), int(end.timestamp()), h)
            hs = _scale_band(hs, band) if not hs.empty else hs
            res["series"][h] = hs["p50"].reindex(idx2) if not hs.empty else pd.Series(np.nan, index=idx2)
            if hs.empty:
                res["mae"][h] = None
                res["coverage"][h] = None
                continue
            j = hs.join(y.rename("y"), how="inner").dropna()
            if len(j) < 8:
                res["mae"][h] = None
                res["coverage"][h] = None
                continue
            res["mae"][h] = round(float((j.p50 - j.y).abs().mean()) * (1 if component in LEVELS else 4), 3)
            res["coverage"][h] = round(float(((j.y >= j.p10) & (j.y <= j.p90)).mean()), 3)
        res["actual"] = y.reindex(idx2)
        res["start"] = s2
        return res

    def cycle(self, now: pd.Timestamp, pub=None, ha=None, extras=None) -> dict:
        fcs = self.forecast(now, ha)
        if extras is not None:
            try:
                issue = int(now.floor("15min").timestamp())
                for k, df in (extras(fcs, now) or {}).items():
                    self.store.put_forecast(issue, k, df[["p10", "p50", "p90"]])
                    fcs[k] = df
            except Exception as exc:
                log.error("planners failed: %s", exc)
        self.last_forecasts = fcs
        act = self.actuals(now, 8)
        tp = self.store.get_stats("price:tibber", "q15", int((now - pd.Timedelta(days=15)).timestamp()))
        act["price"] = tp.reindex(act.index) if not tp.empty else np.nan
        summary = {}
        local_day = now.tz_convert(self.tz).normalize()
        bands = self.store.get_meta("band_factors", {}) or {}
        for c, fc in fcs.items():
            band = self.band_factor(now, c, act)
            bands[c] = round(band, 2)
            fc = _scale_band(fc, band)
            sc = self.score(now, c, act, band)
            # day totals (kWh) in local time: measured so far + expected rest of today, and tomorrow
            if c in LEVELS:
                summary[c] = {"mae": sc["mae"], "coverage": sc["coverage"]}
                if pub is not None:
                    f = fc.iloc[:PUBLISH]
                    u = LEVELS[c]
                    extra = {}
                    if "known" in f:
                        extra["known"] = [bool(x) for x in f["known"]]
                    if c == "price":
                        extra.update(getattr(self, "price_info", {}) or {})
                        extra["attribution"] = "Forecast beyond Tibber: stroomvoorspeller.nl (CC-BY 4.0)"
                    pub.state(f"forecast_{c}", round(float(f.p50.iloc[0]), 4), {
                        "issued": f.index[0].isoformat(), "start": f.index[0].isoformat(), "step_min": 15,
                        "unit": u, "p10": _conv(f.p10, 1), "p50": _conv(f.p50, 1), "p90": _conv(f.p90, 1), **extra})
                    pub.state(f"forecast_{c}_history", sc["mae"].get(24), {
                        "start": sc["start"].isoformat(), "step_min": 15, "unit": u,
                        "actual": _conv(sc["actual"], 1),
                        **{f"h{h}": _conv(sc["series"][h], 1) for h in HORIZONS_H},
                        **{f"mae_{h}h": sc["mae"][h] for h in HORIZONS_H},
                        "coverage_24h": sc["coverage"].get(24)})
                    for h in HORIZONS_H:
                        pub.state(f"forecast_{c}_mae_{h}h", sc["mae"][h])
                continue
            loc = fc.index.tz_convert(self.tz)
            today_m = act[c][act.index.tz_convert(self.tz) >= local_day].sum(min_count=1)
            totals = {
                "today_so_far_kwh": None if pd.isna(today_m) else round(float(today_m), 1),
                "rest_of_today_kwh": round(float(fc.p50[loc.normalize() == local_day].sum()), 1),
                "tomorrow_kwh": round(float(fc.p50[loc.normalize() == local_day + pd.Timedelta(days=1)].sum()), 1),
                "tomorrow_low_kwh": round(float(fc.p10[loc.normalize() == local_day + pd.Timedelta(days=1)].sum()), 1),
                "tomorrow_high_kwh": round(float(fc.p90[loc.normalize() == local_day + pd.Timedelta(days=1)].sum()), 1),
            }
            if totals["today_so_far_kwh"] is not None:
                totals["today_expected_kwh"] = round(totals["today_so_far_kwh"] + totals["rest_of_today_kwh"], 1)
            summary[c] = {"mae": sc["mae"], "coverage": sc["coverage"]}
            if pub is None:
                continue
            fc = fc.iloc[:PUBLISH]
            pub.state(f"forecast_{c}", round(float(fc.p50.iloc[0]) * 4, 3), {
                "issued": fc.index[0].isoformat(), "start": fc.index[0].isoformat(), "step_min": 15,
                "unit": "kW", "p10": _kw(fc.p10), "p50": _kw(fc.p50), "p90": _kw(fc.p90), **totals})
            pub.state(f"forecast_{c}_history", sc["mae"].get(24), {
                "start": sc["start"].isoformat(), "step_min": 15, "unit": "kW",
                "actual": _kw(sc["actual"]),
                **{f"h{h}": _kw(sc["series"][h]) for h in HORIZONS_H},
                **{f"mae_{h}h": sc["mae"][h] for h in HORIZONS_H},
                "coverage_24h": sc["coverage"].get(24)})
            for h in HORIZONS_H:
                pub.state(f"forecast_{c}_mae_{h}h", sc["mae"][h])
        self.store.set_meta("band_factors", bands)
        for c in summary:
            summary[c]["band_factor"] = bands.get(c, 1.0)
        self.store.prune_forecasts(int(now.timestamp()))
        return summary
