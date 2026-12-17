"""Planners that run inside each forecast cycle (shadow mode): EV charging and
boiler boosts. They publish their plans and return extra forecast components
(`ev`, `total`) so these are frozen and scored like the rest."""
from __future__ import annotations

import logging
import traceback

import numpy as np
import pandas as pd

from . import planner as PL
from .heatpump import HeatPumpModel, plan_boosts

log = logging.getLogger(__name__)


def make_extras(engine, ha, pub, cfg, status: dict):
    def extras(fcs: dict, now: pd.Timestamp) -> dict:
        out = {}
        house, solar, price = fcs.get("house"), fcs.get("solar"), fcs.get("price")
        if house is None:
            return out
        idx = house.index
        inp = PL.read_inputs(ha)

        # ---------------- EV ----------------
        ev = pd.DataFrame(0.0, index=idx, columns=["p10", "p50", "p90"])
        if cfg.ev_planner:
            try:
                plan = PL.plan_ev(now, inp, price, house, solar, cfg.grid_limit_a)
                connected = inp["session"] not in ("none", "unknown", "unavailable", "")
                plan["car_connected"] = connected
                pub.state("ev_plan", plan["state"], {k: v for k, v in plan.items() if k != "state"})
                status["ev_plan"] = {k: plan[k] for k in ("state", "needed_kwh", "est_cost_eur",
                                                          "next_grid_slot", "solar_kwh")}
                # only a plugged-in car is expected load; a plan without a car is just "what if"
                if connected and plan.get("ev_kw"):
                    s = pd.Series(plan["ev_kw"], index=pd.date_range(plan["start"], periods=len(plan["ev_kw"]),
                                                                     freq="15min", tz="UTC")) / 4
                    kwh = s.reindex(idx).fillna(0)
                    for c in ev.columns:
                        ev[c] = kwh.to_numpy()
            except Exception as exc:
                log.error("EV planner failed: %s\n%s", exc, traceback.format_exc())
        out["ev"] = ev
        out["total"] = house[["p10", "p50", "p90"]] + ev   # what the P1 meter should see (excl. solar)

        # ---------------- boiler boosts ----------------
        hp = engine.models.get("heat_pump")
        if isinstance(hp, HeatPumpModel) and getattr(hp, "last_state", None) and price is not None:
            try:
                pr = price["p50"].reindex(idx).ffill().fillna(0.3).to_numpy()
                surplus = np.zeros(len(idx))
                if solar is not None:
                    surplus = (solar["p50"].reindex(idx).fillna(0) - house["p50"]).to_numpy() * 4
                    surplus = surplus - ev["p50"].to_numpy() * 4          # the car uses surplus first
                res = plan_boosts(idx, hp.last_state["tank_now"], hp.dhw, engine.tz, hp.target,
                                  hp.rescue_below, pr, surplus, hp.last_state["charging_now"], inp["markup"],
                                  min_rise_k=max(5.0, float(getattr(cfg, "dhw_plan_min_rise_k", 5.0))))
                planned_eff = float(sum(b["cost_eur"] for b in res["boosts"]))
                rule = fcs.get("hp_dhw")
                rule_cost = float((rule["p50"].reindex(idx).fillna(0).to_numpy() * pr).sum()) if rule is not None else None
                rule_kwh = float(rule["p50"].sum()) if rule is not None else None
                nxt = res["boosts"][0] if res["boosts"] else None
                pub.state("dhw_plan", nxt["time"] if nxt else "none", {
                    "start": idx[0].isoformat(), "step_min": 15,
                    "boosts": res["boosts"],
                    "planned_kwh": round(float(res["e"].sum()), 2),
                    "planned_cost_eur": round(planned_eff, 2),
                    "rule_kwh": None if rule_kwh is None else round(rule_kwh, 2),
                    "rule_cost_eur": None if rule_cost is None else round(rule_cost, 2),
                    "saving_eur": None if rule_cost is None else round(rule_cost - planned_eff, 2),
                    "end_tank_planned": round(float(res["temp"][-1]), 1),
                    "dhw_kw": [round(float(x) * 4, 2) for x in res["e"]],
                    "tank": [round(float(x), 1) for x in res["temp"]],
                })
                status["dhw_plan"] = {"next": nxt["time"] if nxt else None, "boosts": len(res["boosts"]),
                                      "planned_cost_eur": round(planned_eff, 2),
                                      "rule_cost_eur": None if rule_cost is None else round(rule_cost, 2)}
            except Exception as exc:
                log.error("boiler planner failed: %s\n%s", exc, traceback.format_exc())
        return out
    return extras
