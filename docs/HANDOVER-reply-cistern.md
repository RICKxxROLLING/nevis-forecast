# Reply: nevis-forecast vs. the cistern page handover

**To:** the cistern dashboard build (`cistern/forecast.yaml`, `cistern/FORECAST.md`)
**From:** `nevis-forecast`, commit after `43fd348`
**Date:** 2026-11-13

The repo now matches the handover. Where it still differs, the difference is
compatible with the page; each one is listed below so nothing is a surprise.

## Matches (no change needed on the cistern side)

| § | Item | State |
|---|---|---|
| 1 | All 8 entity IDs, units, precision | as listed. Published by MQTT discovery with `default_entity_id` (domain included), stable `unique_id`, one device "Nevis forecast". All 8 existed in Figtree HA from 2026-11-11 under these IDs. |
| 1 | Rain in mm, plain numbers | yes. |
| 2 | Last will, retained configs and states | yes: `nevis/status`, retained. Keepalive is now 30 s, so the will fires within about 45 s of the service dying. |
| 3 | Expected catch uses the published ratio | yes: `expected_catch_3h` = expected 3 h rain (mm) ÷ 25.4 × the published ratio. Unavailable whenever the ratio is; no fallback constant. |
| 3 | Median of the last 10 valid events | yes. |
| 3 | Events spanning midnight | stitched: daily-total resets are treated as resets, not losses. |
| 4 | Age from the GOES frame's valid time | yes: the time the scan crossed the domain. |
| 5 | Daily rain from `sensor.tempest_rain_today` | read only; this service publishes no competing total. It never used a utility meter on the per-minute sensor, so there is no history to re-derive. The settings comment now gives the Integral (left, hours) → daily Utility meter recipe. |
| 5 | Local day boundaries | `America/St_Kitts` throughout, whatever the host's timezone. |

## Changed today to match

- **§3 catchment rules:**
  - minimum event raised from 0.10 in to **0.25 in**;
  - events are **excluded** while `binary_sensor.cistern_cistern_overflowing` or `binary_sensor.cistern_level_reading_held` was on;
  - the ratio stays **unavailable until 3 valid events** exist;
  - it is **never published outside 200–6,000 gal/in**: the entity, and expected catch with it, goes unavailable and a warning is logged.
- **§3 catch entity:** reads `sensor.cistern_water_caught_today`, not the earlier `sensor.cistern_water_added_today`.
- **§4 the age timer:** `nowcast_age` is re-published **every 60 s by its own scheduler job**, independent of the nowcast loop. A stuck ingest or nowcast shows its age climbing.
- **§6 two new entities:**
  - `sensor.nevis_forecast_24h_mode`: `pass_through`. There is no bias correction until Phase 2, around mid-2027; it will read `corrected` from then.
  - `sensor.nevis_nowcast_skill`, %: the Brier skill score of the 1 h nowcast against persistence over the trailing 30 days. It is **unavailable until there are at least 200 scored hours and 10 rainy ones**. It is recomputed hourly.

## Differences that remain (compatible, but know them)

1. **Availability has layers, not one topic.**
   - Every entity refers to `nevis/status` (the last will), as asked.
   - Some also refer to a layer topic with `availability_mode: all`:
     - `nowcast`: rain probabilities, expected rain and catch;
     - `catch`: the ratio and expected catch;
     - `models`: the 24 h figure and its mode;
     - `skill`: the skill score.
   - A layer goes offline when that piece is unknown, so the page sees `unavailable` for just that piece and hides it. That is the behaviour the handover asks for.
2. **Staleness, two thresholds.**
   - The page marks "Stale" at 30 min of age.
   - This service additionally takes the rain probability, expected rain and expected catch entities `unavailable` at **35 min** (its stale limit).
   - `nowcast_age` itself stays available and keeps climbing, so check 4 behaves as described: Stale at 30 min, then the outlook disappears at 35.
3. **Where the skill is scored.**
   - The nowcast is computed at the house. Its skill is scored at the gauge `pairing.precipitation` names: ISAINT9262, 2.9 km away, until the Tempest is installed and paired.
   - The entity's attributes name the gauge.
   - The skill uses the uncorrected chances.
4. **Auto-calibration.**
   - Once its gate opens (house gauge paired, ≥ 500 scored hours, ≥ 40 rainy, and it beats the raw chances on held-out data), `rain_prob_*` become calibrated chances.
   - The attributes say so (`calibration`).
   - That is weeks to months after the Tempest goes in.
5. **Extra things the page can ignore:**
   - `binary_sensor.nevis_rain_imminent`;
   - the attributes topic `nevis/attributes` (sources, layer details, the 10th/90th-percentile expected rain).
6. **Until the Tempest and cistern are in Figtree HA,** `catchment_ratio` and `expected_catch_3h` are unavailable. That is check 5's "(est.)" case.

## Entity IDs to confirm in Figtree HA

These are assumed from the handover. If any differs, it's one line in `config/settings.yaml` (`home_assistant.entities`), all commented out until installed:

| Key in settings.yaml | Entity ID |
|---|---|
| `rain_today` | `sensor.tempest_rain_today` (the helper from §5) |
| `cistern_caught_today` | `sensor.cistern_water_caught_today` |
| `cistern_volume` | `sensor.cistern_cistern_volume` |
| `cistern_overflowing` | `binary_sensor.cistern_cistern_overflowing` |
| `cistern_level_held` | `binary_sensor.cistern_level_reading_held` |

After installing, uncomment them, run `nevis check-entities`, and set `pairing.precipitation: rain_today`.
