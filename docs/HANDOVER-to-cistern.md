# Handover: what nevis-forecast now publishes for the cistern page

**For:** Claude Code, working in the cistern repo (`cistern/forecast.yaml`, `cistern/FORECAST.md`)
**From:** the `nevis-forecast` repo
**Date:** 2026-11-13
**Answers:** `HANDOVER-cistern-page.md` (2026-11-13)

The forecast service now implements that handover. This document is the
contract as built: what the page can rely on, the two new entities to add,
and the few places it behaves differently from what you assumed. **No entity
ID differs from your document.**

## 1. Status

| | |
|---|---|
| Deployed | Unraid at Beach, image from commit `1cc97eb` (contract changes), restarted 2026-11-13 14:47 UTC |
| Service checks | all healthy at 14:55 UTC: database, forecasts (6 models), HA ingest, nowcast. Visible satellite, climate and synthetic radar running. |
| Verified in Figtree HA | **Not yet.** The forecast side could not read Figtree's HA when this was written. Run the checks in §7 from your side. |
| Tests | 138 pass, including one test per contract item (`tests/test_handover.py`) |

## 2. Entities (Figtree HA)

All are published by MQTT discovery under the device "Nevis forecast", with a stable `unique_id` and `default_entity_id` including the domain. Discovery configs and states are retained. Units and precision are as you specified.

| Entity ID | State | Unit | Updates | Unavailable when |
|---|---|---|---|---|
| `sensor.nevis_rain_prob_1h` / `_2h` / `_3h` | chance of > 0.2 mm at the house | % (integer) | each nowcast, every 10 min | the nowcast is stale (> 35 min) or could not run |
| `sensor.nevis_expected_rain_3h` | ensemble mean | mm (0.1) | each nowcast | as above |
| `sensor.nevis_expected_catch_3h` | expected rain (in) × the published ratio | gal (integer) | each nowcast | as above, **or** the ratio is unavailable |
| `sensor.nevis_forecast_rain_24h` | median of the 6 models' next-24 h totals (only runs covering all 24 h) | mm (0.1) | every 10 min (models refresh hourly) | no fresh model runs |
| `sensor.nevis_nowcast_age` | minutes since the GOES frame behind the latest nowcast | min (integer) | **every 60 s, own timer** | only when the service is down |
| `sensor.nevis_catchment_ratio` | median of the last 10 valid storms | gal/in (integer) | on change | < 3 valid storms, or the median is outside 200–6,000 |
| **new** `sensor.nevis_forecast_24h_mode` | `pass_through` (until Phase 2, then `corrected`) | none | with the 24 h figure | as the 24 h figure |
| **new** `sensor.nevis_nowcast_skill` | Brier skill score, 1 h nowcast vs persistence, trailing 30 days | % (integer, can be negative) | hourly | < 200 scored hours or < 10 rainy ones |

States are plain numbers (or the two strings above); rain is in mm. An unknown value is never published as 0. A missing piece goes `unavailable` instead.

Also published, which the page can ignore: `binary_sensor.nevis_rain_imminent`, and attributes on `nevis/attributes` (sources, the 10th/90th-percentile 3 h rain, layer details, the calibration state, the skill's gauge and sample size).

## 3. Availability

- **Last will:** every entity refers to `nevis/status`. The keepalive is 30 s, so if the service or its broker link dies, everything goes `unavailable` within about 45 s.
- **Layer topics:** some entities also refer to one, with `availability_mode: all`:
  - `nevis/nowcast/availability`: the rain chances, expected rain, expected catch;
  - `nevis/catch/availability`: the ratio, expected catch;
  - `nevis/models/availability`: the 24 h figure and its mode;
  - `nevis/skill/availability`: the skill score.

  This is more than the single topic you asked for, but it behaves the way the page wants: only the piece that is unknown goes `unavailable`, and the page hides just that.

## 4. Staleness: two thresholds

- `sensor.nevis_nowcast_age` keeps rising every 60 s if the satellite ingest or the nowcast stalls. Your page marks **Stale at 30 min**.
- At **35 min**, this service's own limit, the nowcast entities (chances, expected rain and catch) go `unavailable`, so the rain outlook disappears.
- The age entity stays available throughout.

So check 4 shows: the age climbing, "Stale" from 30 min, then the outlook gone from 35 min.

## 5. Catchment ratio rules as built

- **Per storm:** gallons from `sensor.cistern_water_caught_today` ÷ inches from `sensor.tempest_rain_today`.
  - Storms are rain separated by at least 3 h dry.
  - Inflow is counted from 15 min before the first rain to 2 h after the last.
  - Midnight resets are stitched.
- **Excluded:**
  - storms under 0.25 in;
  - storms during which `binary_sensor.cistern_cistern_overflowing` or `binary_sensor.cistern_level_reading_held` was on;
  - storms where the cistern reached 98% of usable capacity (12,283 gal);
  - storms whose 2 h inflow window hasn't closed yet.
- **Published:** the median of the last 10 valid storms; unavailable below 3; never outside 200–6,000 gal/in.
- **The same value** feeds `expected_catch_3h`, so the page's 24 h gallons and the 3 h figure always use one ratio.

Until the Tempest and cistern are in Figtree HA, the ratio and expected catch stay `unavailable`. Your page should then show the rainfall chart's toggle as *(est.)*.

## 6. Daily rain and day boundaries

- This service **reads** `sensor.tempest_rain_today` (the Integral + daily Utility meter helper you specified) and publishes no competing total. It never used a utility meter on the per-minute sensor, so there is nothing to re-derive.
- Days are `America/St_Kitts` throughout.

## 7. What to do on the cistern side

1. **Add the two new entities** to `cistern/forecast.yaml` if the page should show them: `sensor.nevis_forecast_24h_mode` (text) and `sensor.nevis_nowcast_skill` (%; may be negative; usually unavailable for weeks).
2. **Run the handover's checks in Figtree HA:**
   1. Developer Tools → States: every ID in §2 exists. The catch, ratio, skill and, at night or when stale, the nowcast entities may correctly be `unavailable`.
   2. The cistern setup page's Forecast group matches.
   3. Stop the stack: everything goes `unavailable` within ~45 s.
   4. Stalling the GOES ingest needs the service side. Ask Riley to block `noaa-goes19.s3.amazonaws.com` on the Unraid container. The age should climb, "Stale" should show from 30 min, and the outlook should go from 35.
   5. With no valid storms: the ratio is unavailable and the toggle reads *(est.)*.
   6. After the Tempest helper exists: it resets at local midnight.
3. **Confirm the cistern IDs.** These are what nevis-forecast will read once uncommented in its `config/settings.yaml`:
   - `sensor.cistern_water_caught_today`
   - `sensor.cistern_cistern_volume`
   - `binary_sensor.cistern_cistern_overflowing`
   - `binary_sensor.cistern_level_reading_held`
   - `sensor.tempest_rain_today`

   If any differs, report it; it's one line on this side.

## 8. Things to know (not problems)

- **Calibrated chances later.** Once the house gauge is paired (`pairing.precipitation: rain_today`) and there are ≥ 500 scored hours (≥ 40 rainy), the `rain_prob_*` chances become calibrated against what fell. That only happens if it beats the uncorrected chances on held-out data. The `calibration` attribute says which.
- **Where the skill is scored.** Until then, `nowcast_skill` is scored at ISAINT9262, 2.9 km from the house (named in the attributes).
- **Nothing is a measurement.** Rain chances and expected amounts come from a satellite and model nowcast with a model background and station nearcast. None of it is an observation, and the attributes say so.
