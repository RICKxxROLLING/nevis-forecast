# Hyperlocal forecasting for Nevis — implementation plan

**Status:** plan, not yet started
**Audience:** Claude Code (or any developer) implementing this from scratch
**Last updated:** 2026-11-11

---

## 1. Why this exists

Global weather models run at 9–25 km grid spacing. Nevis is roughly 13 × 10 km
with a 985 m peak. To ECMWF or GFS the island is one grid cell, frequently
treated as open ocean, and every mechanism that actually produces rain here —
trade winds piling into the windward slope, afternoon convection over the peak
— is sub-grid. There is also no usable weather radar: the nearest is Météo-
France's on Guadeloupe, ~250 km southeast, whose coverage does not reliably
reach even Antigua.

The result is that off-the-shelf forecasts for Nevis are poor, and the failure
is structural rather than a bad vendor choice.

The house runs a 13,787 gal rainwater cistern (usable 12,283 gal above the pump
intake) whose level, inflow and consumption are already measured to ±5 mm by an
ESPHome radar gauge. A WeatherFlow Tempest is planned. **That combination is an
unusually good verification dataset** — most amateur forecasting projects cannot
score themselves. This project should exploit that from day one.

### Goals

1. Answer "will it rain here in the next 1–3 hours, and roughly how much water
   will reach the tank" better than any available forecast.
2. Correct day-ahead forecasts for the island's systematic model bias.
3. Prove, with scores, whether either of the above is actually better than
   doing nothing.

### Non-goals

- Replacing the National Hurricane Center. Tropical cyclone guidance comes from
  NHC, full stop.
- Seasonal / monthly outlooks. CIMH's Caribbean Drought Bulletin and CariCOF
  outlooks already do this well; consume them, do not rebuild them.
- Running anything on the Home Assistant OS box.
- Changing the cistern firmware or its dashboard. Forecast output lands in
  Home Assistant and on its own page; the cistern page stays as it is.

---

## 2. Decisions already taken

| Decision | Value |
|---|---|
| Compute host | Unraid server at **Beach** |
| Observations and consumers | Home Assistant at **Figtree**, Nevis |
| Link between them | site-to-site VPN, or public hostname |
| Satellite data path | **Internet only** (NOAA S3). HRIT receiver is a later phase |
| Outputs | Home Assistant entities · standalone web page · verification reports |
| Not an output | the cistern dashboard |

### Topology and its one serious weakness

```
   BEACH (Unraid)                         FIGTREE (Nevis)
   ┌────────────────────────┐             ┌────────────────────────┐
   │ GOES ingest  ──┐       │             │ Home Assistant         │
   │ nowcast engine │       │  VPN/WAN    │  ├ Tempest (planned)   │
   │ MOS engine     ├─ MQTT ├────────────►│  ├ Cistern (ESPHome)   │
   │ TimescaleDB    │       │  small JSON │  └ MQTT integration    │
   │ web + reports ─┘       │◄────────────┤  (reads obs out)       │
   └────────────────────────┘   obs pull  └────────────────────────┘
        heavy satellite
        downloads happen here
```

The topology has a real advantage: bulk satellite downloads happen on Beach's
connection, and only small JSON crosses to Nevis.

It also has a real flaw, which must be stated plainly in the README and not
quietly forgotten: **the forecast is unavailable at Figtree exactly when the WAN
or VPN drops, which is during the storm it was built for.** Mitigations are
availability topics and honest "unavailable" states now, and a GOES HRIT
receiver physically at Figtree later (§9).

---

## 3. Repository layout

```
nevis-forecast/
├─ README.md
├─ docker-compose.yml
├─ .env.example
├─ config/
│  └─ settings.yaml           # domain, thresholds, cadences, entity names
├─ packages/
│  ├─ obs/                    # Phase 0 — HA pull, storage, catchment ratio
│  ├─ goes/                   # Phase 1 — S3 ingest, subsetting, geolocation
│  ├─ nowcast/                # Phase 1 — pysteps pipeline
│  ├─ mos/                    # Phase 2 — forecast logging, training, inference
│  ├─ publish/                # MQTT discovery + state publication
│  ├─ web/                    # FastAPI app + static frontend
│  └─ verify/                 # scoring, baselines, scheduled reports
├─ models/                    # trained MOS artefacts (gitignored, versioned on disk)
└─ tests/
```

**Stack:** Python 3.12, `uv` for dependency management, Docker Compose on
Unraid. `xarray` + `s3fs`/`fsspec` + `h5netcdf` for GOES, `pyproj` for
geolocation, `pysteps` for nowcasting, `lightgbm` + `scikit-learn` for MOS,
`paho-mqtt`, `FastAPI`, `APScheduler`, `pydantic-settings`. TimescaleDB
(Postgres) for time series; Parquet on the array for satellite tiles.

Everything is configuration-driven from `config/settings.yaml`. No coordinates,
thresholds or entity names hardcoded in source.

---

## 4. Phase 0 — observation spine and verification harness

**Build this first and completely. Nothing else is worth starting until data is
accumulating, because Phase 2 needs months of history and Phase 1 cannot be
scored without it.**

### Inputs

From Figtree Home Assistant, via long-lived access token over the VPN:

| Source | Entities |
|---|---|
| Tempest (when installed) | precipitation (1-min accumulation), precipitation type, wind speed/direction, pressure, humidity, temperature, solar radiation, lightning distance/count |
| Cistern | `Cistern volume`, `Usable depth`, `Water caught today`, `Water used today`, `Cistern Net Flow`, `Water depth` |

Note: HA's core WeatherFlow integration is **local UDP only** and its
precipitation sensor reports accumulation over the previous minute, not a daily
total. Build the daily total in HA with a `utility_meter` on a daily cycle and
read that, rather than trying to integrate 1-minute values across the VPN.

Also log, hourly, from Open-Meteo for the Figtree coordinates: forecasts from
**each model separately** (`ecmwf_ifs025`, `gfs_seamless`, `icon_seamless`, and
at least one more), not the `best_match` blend. Home Assistant's core Open-Meteo
integration gives no model choice, so call the API directly.

### Approach

- REST `/api/history/period` for backfill, WebSocket `subscribe_events` for live.
- Store observations at native cadence in TimescaleDB hypertables.
- Store every forecast as issued, with issue time and valid time, so
  forecast/observation pairs can be reconstructed later at any lead time. This
  is the single most important table in the project; get its schema right.
- Derive and store the **catchment ratio**: gallons into the cistern per inch of
  measured rain, per storm event and as a rolling estimate. This replaces the
  `galPerInch: 1373` guess in the cistern dashboard and is itself a maintenance
  signal — a falling ratio means a blocked gutter or a stuck first-flush
  diverter.

### Acceptance criteria

- 14 consecutive days of observations with a gap report showing < 1% missing.
- Forecast/observation pairs queryable by lead time with one SQL call.
- Backfill is idempotent and re-runnable.
- A `verify` command that scores *persistence* and *climatology* baselines.
  Those baselines must exist before any forecast is built, or there is nothing
  to beat.

---

## 5. Phase 1 — GOES nowcasting, 0–3 hours

This is the phase with the highest payoff: the window where models are useless
and satellite is decisive.

### Data

GOES-East is **GOES-19** (it replaced GOES-16 in April 2025). Anonymous S3,
bucket `noaa-goes19`.

Primary product: `ABI-L2-CMIPF` band 13 (10.3 µm clean longwave IR, 2 km, full
disk, every 10 minutes). Band 2 (0.64 µm, 0.5 km) daytime only for sharper
structure; band 7 (3.9 µm) optional for low cloud at night.

> **Verify before relying on it:** the legacy `ABI-L2-RRQPEF` rainfall-rate
> product was scheduled for retirement on **2 November 2026**, replaced by an
> Enterprise Rainfall Rate product (`ABI-L2-FLDK-RRQPE-AWIPS`) distributed via
> NESDIS PDA, with AWS availability unconfirmed. **Do not architect around
> RRQPE.** Check what is actually in the bucket at build time; if a maintained
> rain-rate product is there, use it as an enhancement, but the IR-based path
> must work without it.

### Domain

Nevis centre approximately **17.15 °N, 62.58 °W** — set the exact Figtree House
coordinates in config.

Nowcast domain must extend well **upwind (east)**, because the trades carry
weather in from there and a 3-hour extrapolation at 30 kt reaches ~165 km:

```
lat   16.3 – 18.0 °N
lon   64.0 – 59.5 °W      (~330 km of upwind fetch)
```

At 2 km that is roughly 240 × 95 pixels. Trivial to compute on; the cost is
entirely in getting the pixels.

### Bandwidth — treat as a first-class constraint

A full-disk CMIPF band-13 file is tens of megabytes. Downloading whole files
every 10 minutes is 2–4 GB/day, 60–120 GB/month, and will either break the
budget or get throttled.

**Requirement:** fetch only the domain. GOES L2 files are HDF5-backed netCDF
with internal chunking, so `fsspec` + `h5netcdf` lazy opening and slicing pulls
only the needed chunks. Build this from the start, do not retrofit it.

**Acceptance criterion: under 5 MB per frame, measured and logged.** If that
cannot be met, fall back to a 20- or 30-minute cadence rather than accepting the
bandwidth, and record the decision.

### Pipeline

1. Poll S3 for new frames; maintain a rolling buffer of the last ~12.
2. Reproject from the GOES fixed-grid geostationary projection to a regular
   lat/lon grid using the `goes_imager_projection` attributes via `pyproj`.
   Do not hardcode projection parameters — read them from the file.
3. Derive a rain-proxy field from IR brightness temperature. Start simple
   (a cloud-top temperature threshold / power-law mapping), calibrate the
   mapping against Tempest observations once they exist. Be explicit in the
   code and the UI that this is a proxy, not a measurement.
4. Motion field via `pysteps` (Lucas-Kanade or VET) over the last N frames.
5. Extrapolate 0–3 h. Use `STEPS` or `S-PROG` for a probabilistic ensemble
   rather than a single deterministic field — probability is what the consumer
   actually needs.
6. Reduce to point values at Figtree House and publish.

### Outputs

- Probability of measurable rain at Figtree in the next 1 h / 2 h / 3 h
- Expected accumulation (mm) over the same windows, with an uncertainty range
- **Expected gallons into the cistern**, using the Phase 0 catchment ratio —
  the output that actually drives a decision
- Nowcast age and frame count, for staleness detection

### Acceptance criteria

- Runs every 10 minutes unattended for 14 days without manual intervention.
- Beats persistence and climatology on CSI at the 1 h and 2 h lead times, scored
  against Tempest. **If it does not beat persistence, say so in the report and
  do not ship it as an alarm source.**
- Degrades cleanly: missing frames produce an explicit stale state, never a
  silently old forecast.

---

## 6. Phase 2 — model output statistics, 1–3 days

Dull, cheap, and probably the best value per hour spent. It works *because* the
model thinks Nevis is ocean: that bias is systematic, and systematic bias is
learnable.

### Approach

- Training data: the forecast/observation pairs accumulated in Phase 0. Needs
  **at least 6 months**, ideally spanning both wet and dry seasons.
- Ship the code before the data is ready. Until the pair count passes a
  configured threshold, run in **pass-through mode** — publish the raw
  multi-model consensus and label it as uncorrected.
- Start with quantile mapping for accumulation, and LightGBM for
  probability-of-exceedance at useful thresholds (0.1 / 1 / 5 / 10 mm in 24 h).
- Features: per-model QPF, inter-model spread, wind speed and direction (the
  windward/leeward split is the dominant local effect), humidity, pressure
  tendency, month, and persistence.
- Retrain on a schedule; version every artefact; never overwrite a model without
  keeping the previous one and its scores.

### Acceptance criteria

- Lower Brier score and better reliability than the raw ECMWF forecast, on a
  held-out period the model never saw.
- A reliability diagram in the weekly report.
- Automatic refusal to promote a retrained model that scores worse than the one
  in production.

---

## 7. Phase 3 — WRF at 1 km (gated, probably not worth it)

**Do not start this until Phases 0–2 have run for six months and the
verification reports show a specific gap that downscaling would plausibly fill.**
Record that justification in the repo before writing any code.

> 2026-11-23: development started early, by the owner's choice, as a trial
> on the personal PC (docs/PHASE3-WRF.md). It is not deployed or scored; the
> gate above still decides whether it is ever used, and the kill criteria
> below still apply.

### What it would be

Nested WRF — 9 km / 3 km / 1 km — over the northern Leewards, with GFS 0.25°
boundary conditions from NOMADS, in Docker on the Unraid box. WPS chain
(geogrid / ungrib / metgrid), then real.exe and wrf.exe. Suggested physics:
Thompson microphysics, MYNN or YSU PBL, RRTMG radiation, cumulus parameterisation
off on the 1 km domain.

### Why it probably will not help

- You would be downscaling a parent model that cannot see Nevis. Downscaling
  adds genuine orographic realism — the peak, the windward/leeward contrast,
  entirely absent today — but it cannot invent information about whether a
  particular trade-wind shower forms. That part is close to stochastic.
- 1 km is the convective grey zone: too fine for cumulus parameterisation, too
  coarse to resolve shallow trade cumulus honestly. The rain here comes from
  exactly those. Doing it properly wants 300–500 m, and cost scales roughly with
  the cube of resolution.
- Weeks of setup before you learn whether it beat Open-Meteo, plus
  boundary-condition downloads every cycle, forever.

### Kill criteria

Write these down before starting, and honour them:

- If a cycle cannot complete in under half the forecast lead time, stop.
- If after 3 months it does not beat the Phase 2 MOS on 24 h QPF, stop.
- If it degrades the Unraid box's other duties, stop.

---

## 8. Interfaces

### Home Assistant over MQTT

Broker runs on Unraid beside the pipeline (Beach's HA has Mosquitto, but Beach
is not where the water is). Figtree HA adds the MQTT integration pointing at the
Unraid broker across the VPN.

- MQTT Discovery, retained config topics, one device grouping all entities.
- **Availability topic with a last-will**, so when the VPN drops Figtree shows
  `unavailable` rather than a stale forecast. This is not optional — a silently
  stale rain forecast is worse than none.

Entities:

| Entity | Notes |
|---|---|
| `sensor.nevis_rain_prob_1h` / `_2h` / `_3h` | % |
| `sensor.nevis_expected_rain_3h` | mm |
| `sensor.nevis_expected_catch_3h` | gal, via catchment ratio |
| `binary_sensor.nevis_rain_imminent` | probability over threshold within 60 min |
| `sensor.nevis_forecast_rain_24h` | MOS-corrected |
| `sensor.nevis_nowcast_age` | minutes; diagnostic |
| `sensor.nevis_catchment_ratio` | gal per inch; diagnostic and maintenance signal |

### Standalone web page

FastAPI serving JSON plus a single-page frontend. It exists to show whether the
thing works, so favour diagnosis over polish:

- Satellite loop over the domain, last ~2 h
- Motion vectors overlaid
- Nowcast probability time series for Figtree
- Current scores against baselines, visible on the page rather than buried
- `/health` endpoint for Uptime Kuma at Figtree to monitor

### Verification reports

Scheduled weekly, written as HTML and Markdown to disk and optionally emailed.
Must always include the baselines — persistence, climatology, raw Open-Meteo —
alongside the project's own numbers. A report that only shows our own scores is
a marketing document, not verification.

---

## 9. Later: HRIT at Figtree

Not in scope now, but design so it can be added: the GOES ingest layer should be
an interface with an S3 implementation, so a second implementation can read
locally received frames without touching the nowcast code.

For reference when the time comes: GOES HRIT broadcasts at 1694.1 MHz, 400 kbps
BPSK. NOAA specifies a 1.0 m dish above 10° elevation; from Nevis GOES-East sits
about **65°** above the horizon, close to ideal geometry. An LNB, an SDR and
SatDump yields full-disk 2 km imagery in seven bands every 30 minutes, mesoscale
every 15 minutes when a sector is parked nearby, plus NHC graphics and EMWIN
warnings — with no internet at all. That is the fix for the storm-time weakness
in §2.

---

## 10. Cross-cutting requirements

**Configuration.** One `settings.yaml`, secrets in `.env`. HA token, MQTT
credentials and coordinates never in source or in the image.

**Data retention.** Raw satellite tiles 14 days. Derived fields 2 years.
Observations and forecast pairs indefinitely — they are the asset. Enforce with
a scheduled job, and alert before the share fills rather than after.

**Failure modes to handle explicitly**, each with a test:

- VPN down → entities go unavailable, pipeline keeps running and backfills
- S3 unreachable or a frame missing → stale state published, no crash
- HA token expired → loud, specific error; not a silent empty dataset
- Disk full → graceful stop with an alert
- Clock skew between sites → timestamp everything in UTC, compare explicitly

**Testing.** Unit tests on geolocation and the rain-proxy mapping against known
fixtures. A recorded set of GOES frames committed as test data so the nowcast
pipeline can be tested offline and deterministically. Integration test that
exercises the full loop against a local MQTT broker.

**Honesty requirements.** Two rules that matter more than any feature:

1. Every forecast surface — entity, web page, report — shows its age and its
   skill relative to a baseline.
2. Anything derived from a proxy rather than a measurement says so. IR-derived
   rain rate is a proxy. The catchment ratio is an estimate. Do not launder
   either into a number that looks measured.

---

## 11. Open questions to resolve at build time

1. Does the `noaa-goes19` bucket still carry a maintained rainfall-rate product
   after the 2 Nov 2026 RRQPE retirement, and is the Enterprise replacement on
   AWS? Affects §5 only as an enhancement.
2. Measured bandwidth per frame with chunked reads — determines cadence.
3. Exact Figtree House coordinates and roof catchment area.
4. Whether Figtree HA should point at the Unraid broker, or a broker should run
   at Figtree and bridge to Beach. Bridging survives link flaps better; decide
   after measuring how often the VPN actually drops.
5. Unraid specifics: core count, RAM, and whether the array has headroom for the
   tile cache. Gates Phase 3 entirely.

---

## 12. Build order

```
Phase 0  obs spine + baselines + verification harness   ← start here, alone
Phase 1  GOES ingest → nowcast → MQTT + web
Phase 2  MOS, pass-through until 6 months of pairs exist
Phase 3  WRF, only if the reports justify it
Later    HRIT receiver at Figtree
```

Each phase ships with its scores. A phase that cannot beat its baseline is not
finished — it is evidence, and should be reported as such rather than quietly
enabled.
