# HEMS Forecaster

48-hour forecasts in 15-minute steps (P10 / P50 / P90) for:

| Component | What |
|---|---|
| `house` | Total home consumption **excluding EV charging** (grid import − export + solar − EV) |
| `heat_pump` | Heat pump electricity = `hp_heating` (space heating, learned model) + `hp_dhw` (hot-water charges and Sunday disinfection, simulated from the tank temperature and the boost rules) |
| `washer_dryer` | Washer + dryer |
| `rest` | Everything else (house − heat pump − washer − dryer) |
| `price` | Electricity price (EUR/kWh, all-in): Tibber where published, beyond that the [stroomvoorspeller.nl](https://stroomvoorspeller.nl) forecast (CC-BY 4.0) converted to your Tibber price |
| `solar` | Solar production of all inverters – from the Helios Forecast integration (all installations summed); a learned correction follows later |

EV charging is planned by the EV package; it joins the forecast once the planner moves into this add-on.

## How it works
- **Data** comes from Home Assistant's own statistics: grid and solar from your **Energy dashboard** settings, Tibber's hourly statistics for the time before the P1 meter, devices from the options below. 5-minute statistics give real 15-minute detail for the last ~10 days and everything collected from now on; older hours are spread evenly over their quarters.
- **Weather** from Open-Meteo (archived forecasts for training, the live forecast for prediction), for the location set in Home Assistant.
- **Models**: LightGBM quantile regression per component, retrained nightly (`train_hour`). Features: time of day, weekday, Dutch holidays, season, temperature (now / 24 h / 72 h mean), solar radiation, wind, clouds, consumption 2–7 days earlier, and regime switches (`regime_dates`).
- **Every forecast is frozen** and later compared with what actually happened, per horizon (made 1 h, 24 h and 48 h before each slot).

The first start loads up to `history_days` of history and trains; on the ODROID this can take several minutes. The add-on log shows the Energy dashboard devices and the sources it chose.

## Options
| Option | Meaning |
|---|---|
| `heat_pump` | Energy statistic of the heat pump (default the myUplink total counter) |
| `heat_pump_dhw` | Energy statistic of hot water incl. the element (default myUplink); heating = total − hot water |
| `dhw_tank_temp` | Tank temperature sensor (needs statistics; default myUplink) |
| `cheapest_block_sensor` | Sensor with the planned cheapest blocks in attribute `list` (AIO) – when boosts happen |
| `dhw_boost_below`, `dhw_rescue_below`, `dhw_boost_target` | The rules of the boost automation: boost in the cheap block below 52 °C, any time below 50 °C, to 57.5 °C |
| `heat_pump_power` | Live power sensor of the heat pump (W/kW). Empty = the power sensor set for the heat pump in the Energy dashboard. Where it has statistics, the heat pump's energy per 15 min is taken from it instead of the counter – much smoother when the counter is a cloud value that moves in steps |
| `ev`, `washer`, `dryer` | Energy statistics; leave empty to find them by name in the Energy dashboard |
| `grid_import_fallback`, `grid_export_fallback` | Statistics used for hours without P1 data; empty = Tibber found automatically |
| `presence_trackers` | Device trackers of the residents (phones). Empty = all companion-app trackers (GPS with battery level) |
| `washer_device`, `dryer_device` | Miele status entity per appliance (e.g. `sensor.wasmachine`); empty = derived from the energy sensor's name |
| `ev_planner` | Run the EV planner (publishes `sensor.hems_ev_plan`; the EV package's controller is not changed) |
| `grid_limit_a` | Planning limit per phase for house + car (A); the planner keeps charging below it using the house P90 |
| `dhw_hysteresis` | Fallback for the controller's DHW hysteresis (K) if no `number.*_dhw_hysteresis` entity is found: a charge starts below setpoint − hysteresis. The simulated boost rule uses target − hysteresis − 0.5 |
| `dhw_hysteresis_entity` | Entity with the DHW hysteresis; empty = found automatically (BenPru) and read at every run |
| `dhw_base` | Idle DHW setpoint between boosts (°C) |
| `dhw_plan_targets` | Boost targets the planner may choose from (empty = target − 3, − 1.5, target) |
| `dhw_start_penalty_eur` | Planner penalty per compressor start (wear), default € 0.10 |
| `dhw_plan_min_rise_k` | Boiler planner: a boost may start once the tank is this many K below the target (default and minimum 5 = the heat pump's DHW hysteresis; it does not start a charge from a warmer tank) |
| `regime_dates` | Moments the house behaved differently afterwards (settings changes), ISO format |
| `solar_incomplete_until` | Before this moment not all inverters were in Home Assistant; sunny slots before it are left out of the house/rest training |
| `history_days` | Training history |
| `train_hour` | Local hour for the nightly retrain |

## Entities (via MQTT)
Per component `<c>`:
- `sensor.hems_forecast_<c>` – state: expected kW now; attributes `start`, `step_min`, `p10`, `p50`, `p90` (192 values, kW), and day totals in kWh: `today_so_far_kwh`, `rest_of_today_kwh`, `today_expected_kwh`, `tomorrow_kwh` (P50 sum), `tomorrow_low_kwh` / `tomorrow_high_kwh` (sums of P10 / P90 – a rough range, wider than the true range of the day total).
- `sensor.hems_forecast_<c>_history` – state: MAE (kW) of the 24-h-ahead forecast over the last 7 days; attributes `start` (48 h ago), `actual`, `h1`, `h24`, `h48` (192 values, kW), `mae_1h`, `mae_24h`, `mae_48h`, `coverage_24h` (share of actual values inside P10–P90; ideally ~0.8).
- `sensor.hems_forecast_<c>_mae_1h` / `_24h` / `_48h` – for long-term trends.

Plus `sensor.hems_forecaster_status` with the last run, training backtests (MAE vs. a "same time last week" baseline) and errors.

Commands: publish anything to `hems/cmd/run` (run now), `hems/cmd/retrain` or `hems/cmd/resync` (reload full history).

Keep the large attributes out of the database:
```yaml
recorder:
  exclude:
    entity_globs:
      - sensor.hems_forecast_*_history
    entities:
      - sensor.hems_forecast_house
      - sensor.hems_forecast_heat_pump
      - sensor.hems_forecast_washer_dryer
      - sensor.hems_forecast_rest
```

## Quick check graph (apexcharts-card, HACS)
```yaml
type: custom:apexcharts-card
header: {show: true, title: Huis – forecast}
graph_span: 48h
span: {start: minute}
series:
  - entity: sensor.hems_forecast_house
    name: P50
    data_generator: |
      const s = new Date(entity.attributes.start).getTime();
      return entity.attributes.p50.map((v, i) => [s + i * 900000, v]);
  - entity: sensor.hems_forecast_house
    name: P90
    data_generator: |
      const s = new Date(entity.attributes.start).getTime();
      return entity.attributes.p90.map((v, i) => [s + i * 900000, v]);
```
