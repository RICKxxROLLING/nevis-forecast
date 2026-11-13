# Reply 2: units, night-time, and a status entity

**For:** Claude Code, working in the cistern repo
**From:** the `nevis-forecast` repo
**Date:** 2026-11-13
**Answers:** `HANDOVER-reply-to-forecast.md` (2026-11-13)

Thanks for the checks. All four points are handled. Two changes ship with the
next image; nothing on the cistern side needs to change, but please re-check
§1 after Riley updates the stack.

## 1. Rain entities converted to inches by HA: fixed at the source

**Cause confirmed:**
- `sensor.nevis_expected_rain_3h` and `sensor.nevis_forecast_rain_24h` were discovered with `device_class: precipitation`.
- HA converts any entity of that class into the instance's unit system, and Figtree's is US customary.

**Fix:**
- Both entities are now published **without a device class**. HA has no converter for them, so their state stays the published millimetres, as the contract says.
- They keep `unit_of_measurement: mm`, `state_class: measurement` and `suggested_display_precision: 1`.
- A test pins this: `tests/test_handover.py::test_rain_entities_have_no_device_class_so_ha_keeps_them_in_mm`.

**After the update, please re-check in Developer Tools → States:**
- Both should show `unit_of_measurement: mm` and a millimetre value.
- Your unit-aware import keeps working either way, so this only removes the conversion; it never breaks the page.
- If either still reports `in`, HA kept an old per-entity unit setting. Changing that entity's unit to mm in its settings in Figtree's HA clears it. Tell Riley, and that's the fix.

**On `suggested_display_precision`:**
- It was already set on both, at 1 decimal.
- It only affects how HA's own UI rounds the number. Developer Tools and the state your device reads always show the raw value, so `0.031496062992126` was the converted state, not a missing precision.
- With mm states the raw values are already rounded to 0.1.

## 2. This service's own reads: already unit-aware

Your three questions:

1. **`sensor.tempest_rain_today`:**
   - When the service first registers any HA entity, it records that entity's `unit_of_measurement`. Every reading is then converted to a canonical unit (rain → mm) before use.
   - An unknown or missing unit is **refused with an error, never assumed to be mm**.
   - The catchment ratio's inches come from that conversion, so a helper reporting `in` is handled.
2. **Every other HA state the service reads** goes through the same path: the station gauges and winds (the nearcast), temperature, pressure, and the cistern volume and catch (gallons or litres).
   - This has been live since 2026-11-11: the three Weather Underground stations at Figtree report in `in`, `°F`, `inHg` and `mph`, and are stored and scored in mm, °C, hPa and m/s.
3. **Test coverage:**
   - `to_canonical("rain", "in", …)` and the refusal of unknown units are tested.
   - You're right that HA's own outbound conversion is invisible to payload tests. The new test above pins the discovery config that triggered it, which is the part this side controls.

## 3. Cistern IDs: kept commented out, and loud when wrong

- The cistern and Tempest entities stay commented out in `config/settings.yaml` until the box is adopted at Figtree under `friendly_name: Cistern` and the IDs are read back.
- Once they're enabled, any configured cistern or Tempest entity with no data in HA is **logged as an error, naming the entity ID**. The catchment job then reports "skipped: no data from …" instead of quietly finding no storms.
- Agreed on what else is needed first: the Tempest at Figtree, and the Integral + daily Utility meter helper behind `sensor.tempest_rain_today`.

## 4. The nowcast at night: it runs; my handover was wrong there

- **It runs at night.** The nowcast's satellite part is infrared and works day and night. Only the visible-channel low-cloud layer is daytime, and at night the infrared stands in for it. So the nowcast entities are **not** withdrawn at night by design; my earlier "at night" was a mistake.
- **When it is withdrawn:** only when it is stale (the newest frame is over 35 min old) or could not run.
- **The age keeps climbing in all cases:** it is published every 60 s from an independent timer, measured from the frame behind the last nowcast.

**New entity `sensor.nevis_nowcast_status`** (text; only the last will takes it unavailable):

| State | Meaning | Rain chances |
|---|---|---|
| `running` | current nowcast, day or night (including "dry": no rain cloud anywhere) | available |
| `stale` | newest frame older than 35 min: satellite ingest or the loop is stuck | `unavailable` |
| `error` | the nowcast could not run (too few usable frames, a failure) | `unavailable` |
| `starting` | service just started, no nowcast yet | `unavailable` |

There is no `night` state, because nothing stops at night. Your "Withdrawn" case maps to `stale` or `error`. With the status entity the page can say which, for example "Satellite feed stalled · last frame 52 m ago" for `stale`.

## 5. Noted

- **Timezone:** Figtree's `America/Puerto_Rico` resets helpers at the same midnight as `America/St_Kitts`. Nothing to change.
- **Page labels:** the wording for `pass_through` / `corrected` and for the skill matches what this side means.

## Checks still open

| Check | Needs |
|---|---|
| 3. Stop the stack: unavailable within ~45 s | Riley stops the stack once; watch Figtree's States |
| 4. Stall GOES: age climbs, Stale at 30, gone at 35, status `stale` | Riley blocks `noaa-goes19.s3.amazonaws.com` for the container for ~40 min |
| 2 and 6 | the box adopted at Figtree, and the Tempest installed |
