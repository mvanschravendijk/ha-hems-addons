# Changelog

## 0.6.2
- Fix: 0.6.1 failed to start (start-up code was split by the new hysteresis function). Skip 0.6.1.

## 0.6.1
- The DHW hysteresis is read from the heat pump itself at every run: the `number.*_dhw_hysteresis` entity (BenPru) is found automatically, or set `dhw_hysteresis_entity`. The `dhw_hysteresis` option is only the fallback. Status shows the entity and value.

## 0.6.0
- Hot water follows the heat pump's DHW hysteresis: new option `dhw_hysteresis` (set it to the value in the controller, e.g. 3). The simulated boost rule becomes "boost in the cheap block when the tank is below target − hysteresis − 0.5" (replaces `dhw_boost_below`), and the planner may only start a boost where the heat pump would actually start a charge.
- Boiler planner chooses the **target per boost** (`dhw_plan_targets`, default target − 3, − 1.5 and target, e.g. 54.5 / 56 / 57.5 °C), with a **penalty per compressor start** (`dhw_start_penalty_eur`, default € 0.10) and a **cost per degree that rises with the tank temperature** (~2.5 %/K around the learned charges' mean temperature: the COP falls as the water gets hotter). Boosts list their `target`.
- Option `dhw_base` (idle setpoint, informational for now).
- Rule options take effect without retraining.

## 0.5.5
- Boiler planner cost comparison made like-for-like: the planner's cost now includes the disinfection and any other hot-water energy (before: only its own boosts, while the rules side included the ~7 kWh disinfection), and the difference in tank temperature after 48 h is valued at the average price (`end_state_adjustment_eur`; raw rule cost in `rule_cost_raw_eur`).

## 0.5.4
- Boiler planner back to boosts from ≥ 5 K below the target (minimum enforced): the heat pump only starts a hot-water charge below setpoint − hysteresis (57.5 − 5 = 52.5 °C), so boosts from a warmer tank planned by 0.5.3 could not happen.

## 0.5.3
- Boiler planner: new option `dhw_plan_min_rise_k` (default 3 K, was fixed at 5 K) – the planner may start a boost once the tank is this far below the target. With 5 K a tank still at ~53 °C in the cheap night hours could not be boosted, which forced an expensive rescue boost the next morning.

## 0.5.2
- Washer/dryer: a run may now contain pauses of up to 1.5 h (the Miele energy counter updates in steps) – runs were split into many small pieces, so kWh, duration and "dryer after washer" were far too low.
- Band calibration can also narrow a band that was too wide (factor 0.5–5 instead of 1–5), e.g. the price.
- Boiler temperature: minimum band of ±0.5 K growing to ±2.9 K at 48 h (the busy/quiet scenarios often agree exactly).

## 0.5.1
- The `ev` (and so `total`) forecast only contains planned charging while a car is plugged in. The EV plan itself is still calculated without a car (as the Jinja planner does) and now has `car_connected`.

## 0.5.0
- New components **`ev`** (the add-on EV planner's planned charging per 15 min; 0 when no car is connected) and **`total`** (house + planned EV: what the P1 meter should see without solar), frozen and scored like the others.
- **Boiler boost planner** (shadow mode): `sensor.hems_dhw_plan`. Whenever the tank would otherwise drop below the rescue level (50 °C), it picks the window before that with the lowest average effective price – the grid price, or the export value for the part covered by forecast solar surplus (after the car). Boosts only from tank ≤ target − 5 K; the weekly disinfection stays where it is. Attributes: `boosts` (time, kWh, average price, cost, solar share, reason), `planned_cost_eur` vs `rule_cost_eur` (the current AIO-block rules over the same horizon), planned `tank` and `dhw_kw` per slot. Nothing is controlled yet.

## 0.4.2
- More robust during a Home Assistant restart: connection attempts are retried for ~2 minutes, and a failed cycle is retried after a minute instead of at the next quarter.

## 0.4.1
- **Price forecast** (`sensor.hems_forecast_price`, EUR/kWh all-in, P10/P50/P90 per 15 min): Tibber prices where published; beyond that the stroomvoorspeller.nl forecast (market price with low/high band, CC-BY 4.0), converted to the Tibber price with VAT and an offset measured on the hours where both are known. Attribute `known` marks Tibber slots. Scored against the Tibber prices once published (24/48 h ahead).
- The EV planner uses this price path instead of "same time yesterday + margin".

## 0.4.0
- **EV planner v1** (option `ev_planner`, on by default), running next to the Jinja planner of the EV package ("shadow mode"): publishes `sensor.hems_ev_plan` with the same states and attributes as `sensor.ev_charge_plan` (needed_kwh, deadline, threshold_price, est_cost_eur, next_grid_slot, plan …) plus `ev_kw` (planned charging power per 15 min).
  - Reads the EV package's helpers (target, ready-by, battery, max current, phases, markup, conservative, auto phase switching) and `sensor.ev_soc` / `sensor.ev_session_type`.
  - Uses the forecaster's house load (P50; P90 keeps charging under the connection limit `grid_limit_a`, default 23 A per phase) and solar (P10 when conservative), Tibber prices via `tibber.get_prices` with an estimate for unknown slots, over the whole period until the ready-by time.
  - Publish anything to `hems/cmd/replan` to re-plan right away.

## 0.3.1
- Washer and dryer: known Miele runs on top of the pattern model.
  - Learned per appliance from its energy counter (last 90 days): typical kWh, duration and the shape of the power over a run; and how often / how long after a washer run the dryer starts.
  - Running: the rest of the run from the remaining (and elapsed) time. Programmed / waiting to start: the whole run at the start time. A dryer run is expected after the washer (in P50 if it follows more than half of the time, always in P90).
  - Miele entities are found from the energy sensor's name (e.g. `sensor.wasmachine_energy_consumption` → `sensor.wasmachine`, `_remaining_time`, `_elapsed_time`, `_start`, `_start_in`, `_finish`), or set `washer_device` / `dryer_device`.
  - Learned values in the status: `last_train.models.washer_dryer.runs`.

## 0.3.0
- **Presence**: number of residents at home per 15 min from the phones' device trackers (auto-detected: companion-app trackers with GPS and battery level; or set `presence_trackers`). History comes from the recorder (usually ~10 days) and is stored by the add-on from now on.
- **House and rest** use the stateful model (like space heating): recent use at the moment of forecasting (3 h / 24 h), lead time, and presence then (who is home, for how long, same time yesterday / last week).
- **Band calibration**: per component the P10–P90 band is widened so that ~80 % of the measurements of the last 14 days (24 h ahead) fall inside. Factor shown per component in the status (`scores.<c>.band_factor`); coverage scores use the calibrated band.
- Fix: the daily backtest error of models trained on two lead-time copies per slot was counted twice.

## 0.2.5
- Hot water: tank cooling learned separately for weekdays and weekends (e.g. a later morning shower), plus busy and quiet days (bath evenings) → the boiler part now has a real band: P10 = quiet day, P90 = busy day.
- New forecast `tank_temp` (°C): the expected boiler temperature for the next 48 h with low/high band, scored against the measured tank temperature (error in K). Sensors `sensor.hems_forecast_tank_temp`, `_history`, `_mae_*`.
- Status shows weekday/weekend cooling, the morning peak hours and the busy/quiet day difference.

## 0.2.4
- Fix: a boiler charge that is running when the forecast is made (hot-water energy in the last half hour, or the tank rising) now first finishes to the boost target in the simulation. Before, the half-way tank temperature was treated as the starting point and an extra boost was forecast in the next cheap block.

## 0.2.3
- Boiler model knows the start dip: when a charge starts, the tank sensor drops a few degrees (mixing) before it rises. kWh per kelvin and heating speed are now measured from the bottom of that dip, and the simulation drops the tank by the learned dip at the start of each charge. Status shows `start_dip_k`.

## 0.2.2
- Thermal disinfection is now recognised by the tank going above 61 °C, instead of assuming every Sunday night. Profile and weekly time come from the detected runs (the most recent sets the time); before the first run none is forecast. Status shows `disinfections` and `disinfection_at`.
- Boiler heating speed is measured from the slots in which the tank temperature actually rises (the energy counter smears a charge over more slots).

## 0.2.1
- After an update or a change of sources the add-on now loads the full history of new sensors and retrains right away (0.2.0 kept the old models until 03:00 and only had 3 days of the new hot-water and tank data).

## 0.2.0
- Heat pump forecast v2, split into three parts (published as `hp_heating` and `hp_dhw`, summed in `heat_pump`):
  - **Space heating**: LightGBM on weather and calendar plus the heat pump's recent state when the forecast is made (last 3 h / 24 h) and the lead time.
  - **Hot water**: simulated from the current tank temperature – learned cooling per hour of day, boost in the AIO cheapest block below `dhw_boost_below`, rescue below `dhw_rescue_below`, heating to `dhw_boost_target` at a learned speed and kWh per kelvin.
  - **Thermal disinfection**: average profile of the last 8 Sunday nights.
- Learned hot-water parameters are shown in the status sensor (`last_train.models.heat_pump.dhw`).
- New options: `heat_pump_dhw`, `dhw_tank_temp`, `cheapest_block_sensor`, `dhw_boost_below`, `dhw_rescue_below`, `dhw_boost_target`.

## 0.1.9
- New component `solar`: the Helios Forecast of all installations summed (P10/P50/P90), frozen and scored against the measured production of both inverters like the other components. Sensors `sensor.hems_forecast_solar`, `_history`, `_mae_*`.

## 0.1.8
- Day totals on the forecast sensors: measured today so far, expected rest of today, expected tomorrow (with a rough low/high).

## 0.1.7
- `heat_pump_power` empty now means: use the power sensor configured for the heat pump in the Energy dashboard. The log lists energy and power sensor per device.

## 0.1.6
- New option `heat_pump_power`: heat pump energy per 15 min from the live power sensor's statistics where available, instead of the step-wise cloud counter. Takes effect for the measured line right away; for training at the next retrain.

## 0.1.5
- Fix: sensors without a value yet (e.g. the 24-h error during the first day) were sent as "unknown", which HA rejects for sensors with a unit. The history sensors stayed unavailable, so the dashboard had no measured line. Now sent as "None" (= unknown in HA).

## 0.1.4
- Availability is re-published every cycle, so sensors cannot stay "unavailable" after a quick restart.
- One log line per cycle with the current scores.

## 0.1.3
- New option `solar_incomplete_until`: before this moment not all inverters were measured, so house and rest load are too low whenever the sun shines. Those sunny slots are left out of training for house and rest (no estimated data). Night and dark hours are kept.

## 0.1.2
- Status sensor: `last_train` now includes the training time (`at`) and survives restarts.
- Removed a pandas deprecation warning in the scheduler.

## 0.1.1
- Fix: training failed because scikit-learn was missing; now uses LightGBM's native API.
- A failed first training no longer stops the add-on; it retries in the next cycle.

## 0.1.0
- First version: house (excl. EV), heat pump, washer + dryer and rest forecasts, 48 h in 15-min steps, P10/P50/P90.
- Data from HA statistics (Energy dashboard sources, Tibber fallback before the P1), Open-Meteo weather.
- Frozen forecasts scored at 1 / 24 / 48 h ahead; MQTT discovery sensors.
