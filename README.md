# HEMS add-ons for Home Assistant

Add-on repository for a home energy management system.

| Add-on | |
|---|---|
| [HEMS Forecaster](hems_forecast/DOCS.md) | 48-h energy forecasts (P10/P50/P90, 15-min) for house, heat pump, washer/dryer and rest load, scored per horizon and published via MQTT |

## Install
Settings → Add-ons → Add-on store → ⋮ → **Repositories** → add
`https://github.com/mvanschravendijk/ha-hems-addons`, then install **HEMS Forecaster**.
Requires the Mosquitto broker add-on and the MQTT integration.

No credentials or personal settings are stored in this repository: the add-on gets its Home Assistant and MQTT access from the Supervisor, and your entity choices live in the add-on options on your own device.
