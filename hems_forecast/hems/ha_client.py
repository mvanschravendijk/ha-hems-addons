"""Minimal Home Assistant client: REST for config/states, WebSocket for
energy preferences and recorder statistics. Runs inside the add-on with the
Supervisor token, so no long-lived token has to be configured."""
from __future__ import annotations

import itertools
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import requests
import websocket

log = logging.getLogger(__name__)


class HAClient:
    def __init__(self, base_url: str | None = None, token: str | None = None):
        base = base_url or os.environ.get("HA_URL", "http://supervisor/core")
        self.token = token or os.environ.get("HA_TOKEN") or os.environ["SUPERVISOR_TOKEN"]
        self.rest = base.rstrip("/") + "/api"
        self.ws_url = base.replace("http", "ws", 1).rstrip("/") + "/websocket"
        self._ws = None
        self._ids = itertools.count(1)
        self._session = requests.Session()
        self._session.headers["Authorization"] = f"Bearer {self.token}"

    # ---------------- REST ----------------
    def get_config(self) -> dict:
        r = self._session.get(f"{self.rest}/config", timeout=30)
        r.raise_for_status()
        return r.json()

    def get_state(self, entity_id: str) -> dict | None:
        r = self._session.get(f"{self.rest}/states/{entity_id}", timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    def get_states(self) -> list[dict]:
        r = self._session.get(f"{self.rest}/states", timeout=60)
        r.raise_for_status()
        return r.json()

    def history(self, entity_ids: list[str], start: datetime, end: datetime) -> dict[str, list[tuple[datetime, str]]]:
        """State changes per entity (recorder history, typically only the last ~10 days)."""
        out: dict[str, list[tuple[datetime, str]]] = {e: [] for e in entity_ids}
        if not entity_ids:
            return out
        r = self._session.get(
            f"{self.rest}/history/period/{start.isoformat()}",
            params={"filter_entity_id": ",".join(entity_ids), "end_time": end.isoformat(),
                    "minimal_response": "", "no_attributes": ""}, timeout=120)
        r.raise_for_status()
        for series in r.json():
            if not series:
                continue
            eid = series[0].get("entity_id")
            for row in series:
                ts = row.get("last_changed") or row.get("last_updated")
                if ts and eid in out:
                    out[eid].append((datetime.fromisoformat(ts).astimezone(timezone.utc), row.get("state")))
        return out

    # ---------------- WebSocket ----------------
    def _connect(self):
        ws = websocket.create_connection(self.ws_url, timeout=120)
        first = json.loads(ws.recv())
        if first.get("type") == "auth_required":
            ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            res = json.loads(ws.recv())
            if res.get("type") != "auth_ok":
                raise RuntimeError(f"HA websocket auth failed: {res}")
        self._ws = ws

    def call(self, payload: dict):
        # retries cover a Home Assistant restart (the Supervisor answers 502 meanwhile)
        waits = [0, 5, 10, 20, 30, 60]
        for attempt, wait in enumerate(waits):
            if wait:
                time.sleep(wait)
            try:
                if self._ws is None:
                    self._connect()
                mid = next(self._ids)
                self._ws.send(json.dumps({**payload, "id": mid}))
                while True:
                    msg = json.loads(self._ws.recv())
                    if msg.get("id") == mid:
                        break
                if not msg.get("success", False):
                    raise RuntimeError(f"HA call {payload.get('type')} failed: {msg.get('error')}")
                return msg.get("result")
            except (websocket.WebSocketException, OSError) as exc:
                if attempt == 0:
                    log.warning("websocket error (%s), reconnecting", str(exc)[:120])
                self._ws = None
                if attempt == len(waits) - 1:
                    raise
        return None

    def energy_prefs(self) -> dict:
        return self.call({"type": "energy/get_prefs"}) or {}

    def list_sum_statistic_ids(self) -> list[str]:
        res = self.call({"type": "recorder/list_statistic_ids", "statistic_type": "sum"}) or []
        return [r["statistic_id"] for r in res]

    def statistics_change(self, stat_ids: list[str], start: datetime, end: datetime,
                          period: str) -> dict[str, list[tuple[datetime, float]]]:
        """Energy change per period (kWh) per statistic id. `period` is
        'hour' or '5minute'. Long ranges are fetched in chunks."""
        out: dict[str, list[tuple[datetime, float]]] = {s: [] for s in stat_ids}
        if not stat_ids:
            return out
        chunk = timedelta(days=30 if period == "hour" else 2)
        t = start
        while t < end:
            t2 = min(t + chunk, end)
            res = self.call({
                "type": "recorder/statistics_during_period",
                "start_time": t.isoformat(),
                "end_time": t2.isoformat(),
                "statistic_ids": stat_ids,
                "period": period,
                "types": ["change"],
                "units": {"energy": "kWh"},
            }) or {}
            for sid, rows in res.items():
                for row in rows:
                    ch = row.get("change")
                    if ch is None:
                        continue
                    out.setdefault(sid, []).append((_parse_ts(row["start"]), float(ch)))
            t = t2
        return out


def power_as_energy(ha: "HAClient", stat_ids: list[str], start: datetime, end: datetime,
                    period: str) -> dict[str, list[tuple[datetime, float]]]:
    """Mean power (kW) per period → kWh per period, stored under 'mean:<id>'."""
    hours = 1.0 if period == "hour" else 5 / 60
    out: dict[str, list[tuple[datetime, float]]] = {}
    if not stat_ids:
        return out
    chunk = timedelta(days=30 if period == "hour" else 2)
    t = start
    while t < end:
        t2 = min(t + chunk, end)
        res = ha.call({
            "type": "recorder/statistics_during_period",
            "start_time": t.isoformat(), "end_time": t2.isoformat(),
            "statistic_ids": stat_ids, "period": period,
            "types": ["mean"], "units": {"power": "kW"},
        }) or {}
        for sid, rows in res.items():
            for row in rows:
                if row.get("mean") is None:
                    continue
                out.setdefault("mean:" + sid, []).append((_parse_ts(row["start"]), float(row["mean"]) * hours))
        t = t2
    return out


def temperature_means(ha: "HAClient", stat_ids: list[str], start: datetime, end: datetime,
                      period: str) -> dict[str, list[tuple[datetime, float]]]:
    """Mean temperature (°C) per period, stored under 'temp:<id>'."""
    out: dict[str, list[tuple[datetime, float]]] = {}
    if not stat_ids:
        return out
    chunk = timedelta(days=30 if period == "hour" else 2)
    t = start
    while t < end:
        t2 = min(t + chunk, end)
        res = ha.call({
            "type": "recorder/statistics_during_period",
            "start_time": t.isoformat(), "end_time": t2.isoformat(),
            "statistic_ids": stat_ids, "period": period,
            "types": ["mean"], "units": {"temperature": "°C"},
        }) or {}
        for sid, rows in res.items():
            for row in rows:
                if row.get("mean") is not None:
                    out.setdefault("temp:" + sid, []).append((_parse_ts(row["start"]), float(row["mean"])))
        t = t2
    return out


def _parse_ts(v) -> datetime:
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v / 1000, tz=timezone.utc)
    return datetime.fromisoformat(v).astimezone(timezone.utc)
