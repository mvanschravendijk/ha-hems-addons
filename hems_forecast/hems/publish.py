"""MQTT publishing with Home Assistant discovery.

Per component <c>:
  sensor.hems_forecast_<c>          state: P50 kW for the current slot
                                    attrs: start, step_min, p10/p50/p90 (kW, 192 slots = 48 h)
  sensor.hems_forecast_<c>_history  state: MAE (kW) of the 24-h-ahead forecast, last 7 days
                                    attrs: start (now − 48 h), actual, h1, h24, h48 (kW per slot),
                                           mae_1h/24h/48h, coverage_24h (share of actuals inside P10–P90)
  sensor.hems_forecast_<c>_mae_1h / _24h / _48h   (recorded, for long-term trends)
plus sensor.hems_forecaster_status (last run/train, backtests, sources).
Exclude the forecast/history sensors from the recorder: their attributes
are large and are re-published every 15 min anyway."""
from __future__ import annotations

import json
import logging
import threading

import paho.mqtt.client as mqtt
import requests

from .config import VERSION

log = logging.getLogger(__name__)
DEVICE = {"identifiers": ["hems_forecaster"], "name": "HEMS Forecaster",
          "manufacturer": "ha-hems-addons", "model": "Forecast add-on", "sw_version": VERSION}
NAMES = {"house": "Huis (excl. EV)", "heat_pump": "Warmtepomp", "solar": "Zon",
         "hp_heating": "Warmtepomp verwarming", "hp_dhw": "Warmtepomp boiler", "tank_temp": "Boilertemperatuur",
         "price": "Stroomprijs", "ev": "Auto (gepland)", "total": "Totaal incl. auto",
         "washer_dryer": "Wasmachine + droger", "rest": "Restverbruik"}


def mqtt_service() -> dict:
    import os
    r = requests.get("http://supervisor/services/mqtt",
                     headers={"Authorization": f"Bearer {os.environ['SUPERVISOR_TOKEN']}"}, timeout=30)
    r.raise_for_status()
    return r.json()["data"]


class Publisher:
    def __init__(self, prefix: str, on_command=None):
        self.prefix = prefix
        self.avail = f"{prefix}/status"
        self.on_command = on_command
        self.connected = threading.Event()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="hems_forecast")
        self.client.will_set(self.avail, "offline", retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def connect(self, svc: dict):
        if svc.get("username"):
            self.client.username_pw_set(svc["username"], svc.get("password"))
        self.client.connect(svc["host"], int(svc.get("port", 1883)), keepalive=60)
        self.client.loop_start()
        if not self.connected.wait(30):
            raise RuntimeError("MQTT connect timeout")

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        log.info("MQTT connected (%s)", reason_code)
        client.subscribe(f"{self.prefix}/cmd/#")
        client.publish(self.avail, "online", retain=True)
        self.connected.set()

    def _on_message(self, client, userdata, msg):
        cmd = msg.topic.rsplit("/", 1)[-1]
        log.info("command received: %s", cmd)
        if self.on_command:
            self.on_command(cmd)

    # ---------- discovery ----------
    def _sensor(self, obj: str, name: str, unit: str | None = None, device_class: str | None = None,
                state_class: str | None = None, attrs: bool = True, icon: str | None = None):
        cfg = {
            "name": name,
            "unique_id": f"hems_{obj}",
            "default_entity_id": f"sensor.hems_{obj}",
            "state_topic": f"{self.prefix}/{obj}/state",
            "availability_topic": self.avail,
            "device": DEVICE,
        }
        if attrs:
            cfg["json_attributes_topic"] = f"{self.prefix}/{obj}/attr"
        for k, v in (("unit_of_measurement", unit), ("device_class", device_class),
                     ("state_class", state_class), ("icon", icon)):
            if v:
                cfg[k] = v
        self.client.publish(f"homeassistant/sensor/hems/{obj}/config", json.dumps(cfg), retain=True)

    def discovery(self, components, levels: dict | None = None):
        levels = levels or {}
        for c in components:
            n = NAMES.get(c, c)
            unit = levels.get(c, "kW")
            dc = {"°C": "temperature", "kW": "power"}.get(unit)
            self._sensor(f"forecast_{c}", f"Forecast {n}", unit, dc, icon="mdi:chart-bell-curve")
            self._sensor(f"forecast_{c}_history", f"Forecast {n} historie", unit, icon="mdi:history")
            for h in (1, 24, 48):
                self._sensor(f"forecast_{c}_mae_{h}h", f"Forecast {n} MAE {h}h", "K" if unit == "°C" else unit,
                             state_class="measurement", attrs=False, icon="mdi:target")
        self._sensor("forecaster_status", "Forecaster status", icon="mdi:information-outline")

    def online(self):
        self.client.publish(self.avail, "online", retain=True)

    # ---------- state ----------
    def state(self, obj: str, value, attrs: dict | None = None):
        # "None" is what HA's MQTT sensor understands as "no value" (state: unknown).
        # A text like "unknown" is rejected by sensors with a unit and the entity
        # stays unavailable – attributes included.
        self.client.publish(f"{self.prefix}/{obj}/state", "None" if value is None else str(value), retain=True)
        if attrs is not None:
            self.client.publish(f"{self.prefix}/{obj}/attr", json.dumps(attrs, separators=(",", ":")), retain=True)
