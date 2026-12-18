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
                hyst = float(getattr(cfg, "dhw_hysteresis", 5.0))
                tops = tuple(float(x) for x in (getattr(cfg, "dhw_plan_targets", None) or
                                                (hp.target - 3.0, hp.target - 1.5, hp.target)))
                res = plan_boosts(idx, hp.last_state["tank_now"], hp.dhw, engine.tz, hp.target,
                                  hp.rescue_below, pr, surplus, hp.last_state["charging_now"], inp["markup"],
                                  min_rise_k=hyst, hysteresis=hyst, targets=tops,
                                  start_penalty=float(getattr(cfg, "dhw_start_penalty_eur", 0.10)))
                # like-for-like comparison over the same 48 h:
                #  - both include everything the boiler uses (boosts, rescues, disinfection)
                #  - solar credit for the planner's boosts (export value for the covered share)
                #  - heat left in the tank at the end is valued at the average price
                boost_cost = float(sum(b["cost_eur"] for b in res["boosts"]))
                in_boost = np.zeros(len(idx), bool)
                for b in res["boosts"]:
                    i0 = int(np.searchsorted(idx.asi8, pd.Timestamp(b["start"]).value))
                    n_sl = int(round(b["kwh"] / max(res["e"][i0], 1e-6))) if i0 < len(idx) and res["e"][i0] > 0 else 0
                    in_boost[i0:i0 + n_sl] = True
                other_cost = float((res["e"] * pr)[~in_boost].sum())
                planned_total = boost_cost + other_cost
                rule = fcs.get("hp_dhw")
                tank_rule = fcs.get("tank_temp")
                avg_p = float(np.mean(pr))
                rule_cost = rule_kwh = end_rule = None
                if rule is not None:
                    re_ = rule["p50"].reindex(idx).fillna(0).to_numpy()
                    rule_cost = float((re_ * pr).sum())
                    rule_kwh = float(re_.sum())
                end_plan = float(res["temp"][-1])
                end_adj = 0.0
                if tank_rule is not None and rule_cost is not None:
                    end_rule = float(tank_rule["p50"].reindex(idx).ffill().iloc[-1])
                    # a warmer tank at the end is heat still to be used: credit it to that program
                    end_adj = (end_rule - end_plan) * hp.dhw.kwh_per_k * avg_p
                    rule_cost_adj = rule_cost - end_adj
                else:
                    rule_cost_adj = rule_cost
                nxt = res["boosts"][0] if res["boosts"] else None
                pub.state("dhw_plan", nxt["time"] if nxt else "none", {
                    "start": idx[0].isoformat(), "step_min": 15,
                    "boosts": res["boosts"],
                    "planned_kwh": round(float(res["e"].sum()), 2),
                    "planned_cost_eur": round(planned_total, 2),
                    "rule_kwh": None if rule_kwh is None else round(rule_kwh, 2),
                    "rule_cost_eur": None if rule_cost_adj is None else round(rule_cost_adj, 2),
                    "rule_cost_raw_eur": None if rule_cost is None else round(rule_cost, 2),
                    "end_tank_planned": round(end_plan, 1),
                    "end_tank_rule": None if end_rule is None else round(end_rule, 1),
                    "end_state_adjustment_eur": round(end_adj, 2),
                    "saving_eur": None if rule_cost_adj is None else round(rule_cost_adj - planned_total, 2),
                    "dhw_kw": [round(float(x) * 4, 2) for x in res["e"]],
                    "tank": [round(float(x), 1) for x in res["temp"]],
                })
                status["dhw_plan"] = {"next": nxt["time"] if nxt else None, "boosts": len(res["boosts"]),
                                      "planned_cost_eur": round(planned_total, 2),
                                      "rule_cost_eur": None if rule_cost_adj is None else round(rule_cost_adj, 2)}
            except Exception as exc:
                log.error("boiler planner failed: %s\n%s", exc, traceback.format_exc())
        return out
    return extras
