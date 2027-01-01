# nevis-forecast

Hyperlocal rain forecasting for Figtree House, Nevis, and the verification needed to prove whether it works.

Global models see Nevis as one grid cell, often as open ocean, and there is no usable radar. This project logs what the models say, measures what actually falls (Tempest and cistern), and scores every forecast against baselines. The full plan is in [`docs/PLAN.md`](docs/PLAN.md).

## The weakness this design has, stated plainly

**The forecast is unavailable at Figtree exactly when the WAN or VPN drops, which is during the storm it was built for.** Compute runs at Beach and Figtree receives small JSON over the link. Mitigations now: availability topics with a last-will, so Home Assistant shows `unavailable` rather than a stale forecast, plus automatic backfill when the link returns. The real fix is a GOES HRIT receiver at Figtree (plan §9).

## Status

| Phase | State |
|---|---|
| 0: observation spine, forecast log, baselines, gap report | **running on Unraid since 2026-11-11**; acceptance (14 clean days) can start counting about 16 Nov |
| 1: GOES nowcast, MQTT entities, satellite loop | **running since 2026-11-11; 9 entities live in Figtree HA; unverified** |
| 1b: warm-shower layers (visible low cloud, model background, station nearcast) | **built 2026-11-12; deploy with the next image; unverified** |
| AROME-Antilles as a sixth model (the Phase 3 test) | **logging since 2026-11-11** |
| Synthetic radar over Nevis (from the layered nowcast) | **built 2026-11-12; deploy with the next image** |
| Beach site, stage 1 (Tempest, HRRR/NBM, scores, climate, page) | **running since 2026-11-14** |
| Beach radar nowcast (MRMS) and radar map | **built 2026-11-14; deploy with the next image and the new Beach settings.yaml** |
| Climate context (ERA5 1991–, SPI drought index, ENSO) | **built 2026-11-12; deploy with the next image** |
| 2: MOS (bias correction) | **built 2026-11-18; pass-through until 180 day-ahead cases with 30 wet days** (Beach about May 2027; Nevis a few months after the Tempest) |
| 3: WRF 1 km | gated; if opened, a trial on a personal PC first (below) |

What has been checked and what hasn't:

- Tests: 121 pass locally (2026-11-12), plus the database and broker tests in CI, including the ones that need TimescaleDB and a Mosquitto broker. CI also smoke-tests the image. Phase 0 covers resets and noise in daily totals, hourly rollup completeness, coverage gaps, an expired-token error, clock skew, per-model failure isolation, no-leakage climatology, scores, and catchment-ratio recovery with overflow exclusion.
- Phase 1 tests run offline on 11 **recorded GOES-19 frames** (`tests/fixtures/goes`, 516 KB). They come from deep convection on 8 Nov and clear sky on 11 Nov, cut down to the domain but read by the full-disk code path. The tests cover geolocation against the GOES-R PUG worked example, motion direction, the STEPS ensemble, dry, stale and gap states, the S3 outage, publish failure, MQTT availability, and scoring with no look-ahead.
- The live GOES path was exercised on 2026-11-11. Each frame cost 1.4–1.8 MB using range reads (the budget is 5 MB), and a full cycle of 5 frames plus the nowcast took 7 s. The nowcast itself has **no skill measured yet**.
- The live Open-Meteo API was exercised for all 5 configured models (2026-11-11). All returned 96 h of complete hourly data, about 1.7 KB gzipped per fetch.
- The database integration tests (idempotent backfill, the pairs-by-lead query) only run where TimescaleDB is available. CI runs them on every push.
- **Interim observations come from nearby weather stations.** As of 2026-11-11 Figtree HA has no Tempest and no cistern gauge (install planned around mid-December 2026). Until then the scored gauge is the Weather Underground station ISAINT9262, with ISAINTTH45 (leeward) and ISAINTGE361 (Pond Hill, closest to the house) logged and scored alongside it. The decision on making Pond Hill the scored gauge is due around 25 Nov 2026. That station is not the house, so its scores mean "rain near Figtree". The catchment ratio needs the house gauges and skips itself until they exist. The Tempest and cistern entries are already in `settings.yaml`, commented out.

## AROME-Antilles (the Phase 3 test)

Météo-France's **AROME Outre-Mer Antilles** is a regional model at about 2.5 km that resolves convection directly. It runs at 00/06/12/18 UTC out to 48 h, and its domain covers 9.7–22.9 °N, 75.3–51.7 °W. Its terrain includes Nevis: 123 m at the house's grid cell and 488 m at ISAINT9262's, where the global models put a single 763 m cell, or ocean. It is open data (Licence Ouverte 2.0) in a public object store, with no key. The service logs it as a sixth model, `arome_antilles`, and verification scores it beside the five Open-Meteo models, the baselines and the nowcast.

- **Bandwidth.** Each lead hour's surface file is about 5 MB, but the service reads only each message's first kilobyte over range requests to find the rain field, then fetches just that one. Measured on 2026-11-11: about 15 MB per run, roughly 60 MB a day.
- **Latency.** Météo-France publishes each run 6.5–7 h after it starts, so by the time it arrives its first hours are already past. It competes on the day-ahead totals, not the next few hours.
- **Storage.** A run is stored once, when all 48 hours are present: `model_init_time` is the run, and `fetched_at` (the issue time for scoring) is when we had it. It is never back-filled from an older run, and never stored if under 90% of its values could be read. Each field is checked by GRIB short name, because Météo-France encodes accumulated rain at code 0/1/52, not the WMO 0/1/8.
- **Why it matters.** If AROME doesn't beat the global models at Nevis, a home-run 1 km WRF very likely won't either, and Phase 3 stays shelved. Its scores are the evidence the plan's gate asks for.
- **Antilles radar archive (from 2026-11-30).** Météo-France's Antilles radar mosaic, from Le Moule (Guadeloupe) and Diamant (Martinique), is saved every 5 minutes as delivered. Each frame is a 500 m rain map (ODIM HDF5, with a per-pixel quality index) and a 1 km reflectivity map, about 90 MB a day under `/data/mfradar/YYYY/MM/DD/`.
  - The API only serves the newest frame, so anything not saved is lost. It needs a free key, `METEOFRANCE_API_KEY` in `.env`, and runs only at sites inside the mosaic.
  - Checked on 2026-11-30: Nevis is 161 km from Le Moule, inside its 256 km range. The beam's centre is about 1.6 km up over Nevis, and the quality index is about 62 there, 68–73 over the sea upwind, and about 34 at the far north-west of the 1 km model's domain.
  - It's for checking where and when showers fall. The gauges stay the measure of how much.
  - **Radar-only nowcast (candidate, from 2026-11-30).** Each 10-minute cycle also runs the same ensemble on these frames alone: 500 m pixels averaged onto the nowcast grid, pixels below quality 20 left out, every other frame so steps stay 10 min apart.
    - It has no satellite input and no warm-shower layers.
    - It's stored beside the main run as `<point>|radar` and scored as "nowcast, radar only (Météo-France)" in the Scores table and weekly reports.
    - It isn't published. It replaces the satellite nowcast only if it beats it on the gauges.
- **Hardware for Phase 3,** recorded 2026-11-11: the Unraid box is an i7-4790K (4 cores / 8 threads, 2014, DDR3) with 31 GB RAM. The plan's 9/3/1 km WRF would need about 5–8 h per 48 h run there, so the box is not suitable. That socket has no faster CPU to swap in, so any upgrade means a new board, CPU and RAM.

### Phase 3 plan (decided 2026-11-11)

Buy no hardware until a trial earns it.

1. **Gate.** Phases 0–2 have run for six months (mid-2027 at the earliest), and the reports, AROME-Antilles included, show a specific day-ahead gap that 1 km terrain could plausibly fill. Write that justification here before any code.
2. **Trial machine:** the personal PC at Beach, a Ryzen 7 3800X (8 cores / 16 threads, AVX2).
   - Runs WRF 9/3/1 km in WSL2 or a Linux container, **one run a day, overnight**, from the 00 UTC GFS: an estimated 2.5–4 h per 48 h run.
   - Results go straight into the Unraid TimescaleDB as one more model (`wrf_1km`), over the LAN only, never exposed beyond it. Verification, the web page and convergence then pick it up unchanged.
   - Nights the PC is off are missing runs, and are reported as such.
3. **Kill criteria,** written down before starting: a run must finish in under half its lead time, and within 3 months it must beat the Phase 2 correction on 24 h rain totals. If it doesn't, stop, and Phase 3 is closed with the evidence.
4. **Only if it wins:** upgrade the Unraid box (AM4 Ryzen 9 5950X with DDR4 on a budget, or used EPYC Rome with used server RAM), with WRF pinned to its own cores and capped in memory. Or keep the PC if one overnight run a day is enough. Recheck prices then, because DRAM was expensive in late 2026.

## How Phase 1 works

```
NOAA S3 noaa-goes19 ──HTTP range reads, ~1.7 MB/frame──► domain tile (2 km, 16.3–18.0 °N, 64.0–59.5 °W)
   every 10 min                                          └─► goes_frame (bytes used, Tb at house/station)
tiles (last 3 frames) ──VET motion on IR──► rain PROXY advected: STEPS ensemble (20 members, 3.5 h)
                                             └─► nowcast_run + nowcast_point (whole ensemble per point)
                                                   ├─► MQTT → Figtree HA entities (unavailable when stale)
                                                   ├─► web: probabilities, satellite loop, motion arrows
                                                   └─► verify: scored at the rain gauge vs persistence, climatology
```

- **The rain estimate is a proxy.** It maps cloud-top temperature to rain rate with the Auto-Estimator power law (Vicente et al. 1998), treating anything warmer than 253 K as dry. Deep convection is what it can see. **It cannot see warm trade-wind showers**, whose tops sit at 270–285 K, and those bring much of Nevis's rain. Expect it to miss them until the law is calibrated against the Tempest. Every surface labels it a proxy.
- **Motion is tracked on the infrared image**, not the rain field. On days with only shallow cloud, it locks onto high cirrus. In November that cirrus moves *eastward* on the westerlies aloft (measured on 11 Nov: from 279° at 28 km/h), while the trade showers move west. That doesn't matter when the proxy sees no rain, but it is a real limit for the shallow showers.
- **Ensemble.** STEPS (pysteps) runs when at least 2% of the domain is wet. Below that, an advection ensemble with perturbed motion runs instead. With no cold cloud anywhere, the run is "dry", and it says why.
- **Parallax and geolocation:** each point averages over a 5 km radius.
- **Stale is explicit.** A newest frame older than 35 min, too few consecutive frames, or a failed run is stored as such. MQTT then marks the nowcast entities `unavailable`, and `/health` returns 503. An old forecast is never presented as current.
- **Scoring.** The run's whole ensemble is stored for each point, so verification can line it up with clock hours. Each hour uses the latest run issued at or before that hour, and no more than 30 min before it. The nowcast is scored at the station whose gauge `pairing` uses (ISAINT9262 for now), not at the house. Every other station in `stations` gets its own tables in the weekly report.
### Warm-shower layers (added 2026-11-12)

The IR proxy is blind to trade-wind showers, so three layers sit on top of it. Each run stores the satellite part on its own (`sat_member_mm`) next to the full forecast, and the weekly report scores both: "nowcast" and "nowcast, satellite only". If the full nowcast doesn't beat the satellite part, the layers aren't helping, and the report shows it.

1. **Visible low cloud (day).** Band 2 (0.64 µm, 0.5 km) from the CONUS sector, for Nevis and about 170 km of sea upwind. It costs 2.7–3.0 MB per sunlit frame (about 180 MB a day), and it is fetched only while the sun is at least 12° up. Cloud is sea pixels brighter than 0.22 after correcting for the sun angle. At night the IR image stands in: sea pixels a few K colder than clear sea, but warmer than the proxy's cold-top limit. Islands are masked out with a land mask built from AROME's terrain and shipped in the package.
2. **Model background.** Each fresh model run gives an hourly shower chance. That's its own rain probability where Open-Meteo has one, otherwise a yes or no from ≥ 0.1 mm. The runs are averaged with a small prior (4% an hour), because a dry consensus is still not certainty. The chance is then scaled by the low-cloud cover where the air arriving at the point is now: ×0.3 over clear sea, up to ×2 over a field of cumulus. Members get random showers at that chance, sized like the wet models' hour (at least 0.5 mm).
3. **Station nearcast.** When a gauge has gained ≥ 0.2 mm in the last 20 min, the shower is carried downwind. Any point within 3 km of its track gets it at the expected arrival time, with a 70% chance falling to 0% at the track's edge, and a timing spread. Lead time is minutes, because the gauges are 1–6 km apart.

**Steering** for layers 2 and 3:
- **Order:** the stations' measured wind, then the models' 10 m wind, then the climatological trades (from 85° at 25 km/h). Surface winds are scaled ×1.4 to cloud level.
- **The low cloud's own motion** is used only when it agrees within 60°, because tracking sparse cumulus is noisy. On 11 Nov it said "toward the east", which was wrong.

**Terrain.** The model background and station nearcast are scaled at each point and radar square by `exp(0.6 · height km + 0.8 · upslope m/s)`, clipped to 0.4–2.5.
- **Upslope speed** is the steering wind times the terrain slope (shipped elevation, smoothed to ~1 km), taken ~6 min upwind, because rain formed over a slope lands a little downwind.
- **For easterly trades** it comes out at ×2–2.5 over the windward heights and around Pond Hill, ×0.6 on the lee coast at Charlestown and Paradise, and ×1 at sea.
- **The satellite layer is not scaled.** The weekly "satellite only" score shows whether all this helps.

**Synthetic radar.** Each current run also produces the whole ensemble on a ~1 km grid over Nevis (16 × 16 squares, 17.08–17.23 °N, 62.67–62.52 °W):
- the satellite field is sampled there, and the model background and station nearcast are run for every square;
- the page animates each square's chance of rain (≥ 0.05 mm in that 10 min) over 3.5 h, with a chart of the house's square, and hovering a square shows its chance and expected rate;
- it is labelled as a map of the forecast, not a measurement, and drawn as stale when the nowcast is.

`/api/radar` serves it, from `radar_latest.npz` in the tiles folder.

**Auto-calibration** (`verify/calibrate.py`, daily at 05:30 UTC):
- **What it does:** corrects the nowcast's 1, 2 and 3 h rain chances against what actually fell, with a two-parameter logistic map (Platt scaling) fitted on the last 90 days. It corrects the net effect of all the layers; their settings stay as configured.
- **The gate:** it is **off until all three hold**:
  - the scored gauge is the house's own (`rain_today`, the Tempest), never a station kilometres away;
  - there are ≥ 500 complete hourly cases;
  - there are ≥ 40 rainy hours.
- **Adoption:** a fit is used only if it beats the uncorrected chances on the newest third of the cases, which it wasn't fitted on. A later fit that fails its check switches that window off again.
- **Where it shows:** every fit is stored in `calibration_fit`. The page shows the gate's progress, then the fit; Home Assistant gets the corrected chances, with the state in the `calibration` attribute.

**Every number above is an uncalibrated starting guess,** set in `nowcast.background` and `nowcast.nearcast`. The Tempest and the weekly scores will tune them.

- **The HRIT seam (§9):** `FrameSource` has an S3 implementation and a local-directory one. The local one reads the test fixtures today and can read HRIT-received files later.

## Phase 2: bias correction (MOS)

`packages/mos`, retrained weekly (Sundays 06:50 UTC) and once at every start; `nevis mos-train` runs it by hand.

- **Cases:** one per day, issued at 12 UTC, for the next 24 h, built only from runs fetched before then.
  - **Features:** each model's 24 h rain, the median, spread and count of the models, and the share of models at or above each threshold.
  - **Also:** the primary model's (ECMWF's) mean 10 m wind as east/north components (the windward/leeward split), humidity and pressure change over the window, the month, and the rain in the previous 24 h.
- **Amount:** quantile mapping of the model median onto the observed distribution, which fixes a systematic under- or over-forecast.
- **Chance of ≥ 0.1 / 1 / 5 / 10 mm:** small, heavily regularised LightGBM models. A threshold with fewer than 10 cases on either side keeps the raw share of models instead, and says so.
- **Past years (Nevis, from 1 Jan 2027):** until a model trained here is promoted, `packages/mos/history.json` gives the chances. It was trained on about 1,000 past days of Open-Meteo's archived day-ahead forecasts against one Nevis gauge, and scored on 43 later days at the cottage: mean Brier 0.134, against 0.233 for raw ECMWF. Amounts didn't improve, so they stay the raw median. The page shows chances for the next 24 hours and tomorrow only, because the skill was weaker on day two and gone on day three. `mos.use_history: false` turns it off.
- **Gate:** **pass-through** until there are 180 complete cases with 30 wet days (≥ 1 mm). Until then Home Assistant gets the raw model median, with `forecast_24h_mode: pass_through`.
- **Promotion:** each retrain is fitted on the older days and scored on the newest 30%, which it never saw. It's promoted only if its mean Brier score beats raw ECMWF **and** the current model on those days; then it's refitted on everything.
  - Every attempt is stored in `mos_model` with its scores.
  - Artefacts in `/data/mos/` are never overwritten.
- **When a model is promoted:** `sensor.<site>_forecast_rain_24h` becomes the corrected amount, `forecast_24h_mode` becomes `corrected`, and the chances go in the `chance_24h` attribute.
- **The page's "Bias correction" card** shows the gate's progress, then the held-out scores per threshold against raw ECMWF and the consensus, and a reliability table.

## Climate: is this a normal year?

The gauges only go back to November 2026, so the long view comes from **ERA5** (ECMWF reanalysis, daily rain from 1991, via Open-Meteo's free historical API). It uses the fixed ERA5 cell that holds Nevis's high ground (17.25 °N, 62.5 °W), never the house's coordinates. That's one request on first start, then a daily refresh of the last 21 days, because ERA5 is revised for a few days after release.
- **Filling ERA5's lag.** ERA5 runs 5–7 days behind. Those days, up to yesterday in Nevis, are filled from ECMWF IFS forecasts (Open-Meteo's forecast archive). They are scaled to ERA5 by the ratio of the two over the last year of overlap: ×0.79 on 2026-11-12. They're marked provisional on the page, and ERA5 replaces them as it catches up. ENSO comes from **NOAA CPC's Oceanic Niño Index**. Everything is judged against the 1991–2020 normal:

- **Rolling totals** over 30 days, 3, 6 and 12 months, as % of normal, plus their percentile against the same calendar window in every baseline year.
- **SPI** (Standardized Precipitation Index) at 1, 3, 6 and 12 months: a gamma fit per calendar month, with the standard drought classes (−1 moderate, −1.5 severe, −2 extreme).
- **Year to date** against the baseline's 10th/50th/90th percentile curves, the season so far, dry spells, annual totals with a linear trend, and wet-season rain by ENSO phase.
- **The gauge beside ERA5** on the same complete days, so their ratio is visible as the local record grows.

**The caveat, shown on the page:** ERA5 sees Nevis as one 25 km cell, mostly sea, with a 1991–2020 normal of about 700 mm a year. That's well below the island's real rain, so use it for how unusual a period is, not for amounts. CHIRPS (5 km) would be better for totals, but its point service now needs a login; noted for later.

**First run, 2026-11-12, data to 12 Nov (6–12 Nov provisional):**
- **The last 30 days** had 51% of normal rain, the 7th percentile, despite ~35 mm on 7–8 Nov.
- **The last 3 months** had 63% of normal.
- **SPI:** −1.13 to −1.45 at every timescale, moderate drought.
- **ENSO:** very strong El Niño (ONI +2.46, Aug–Oct). Since 1991, wet seasons have averaged 93% of normal in El Niño years and 130% in La Niña years.

`nevis climate` updates the record and prints the same numbers.

## Beach: the second site

The same code and image, run as a second pair of containers. Settings are in [config/beach/settings.yaml](config/beach/settings.yaml). Started 2026-11-14.

- **Observations:** the WeatherFlow Tempest at the house, from **Beach Home Assistant** (`sensor.weather_station_*`).
  - **Rain** comes from the Tempest's **precipitation intensity** (in/h), integrated over time by this service (`kind: rate`). HA's own "Daily Rain Total" is not used: it's a utility meter on the per-minute precipitation sensor, and it under-counts because a meter only counts rises. On 2026-11-12 it recorded 0.0018 in for 0.0057 in that fell.
  - Every unit (in/h, °F, inHg, mph) is converted on the way in.
- **Models:** ECMWF, GFS, ICON, GEM, **HRRR** (3 km, hourly runs) and **NBM** (the NWS's bias-corrected blend), each logged and scored separately.
- **Radar nowcast (stage 2, 2026-11-14):** NOAA's **MRMS** radar mosaic, the measured rain rate from every NEXRAD radar on a 1 km grid, published every 2 minutes on the public AWS bucket `noaa-mrms-pds`.
  - One frame every 10 minutes (about 0.5 MB, about 75 MB a day), averaged onto a 2 km grid over a 4° × 5° area around the house.
  - It feeds the same STEPS ensemble as Nevis, with motion tracked on the rain itself in dB, not a cloud-top proxy. That's the use pysteps was designed for.
  - The page shows a real radar loop for the last 2 hours, and the radar card shows the nowcast's chance of rain over about 100 km around the house, on an OpenStreetMap coastline.
  - The Caribbean layers (warm-shower background, station nearcast, terrain) are off: radar sees every shower.
- **Not at Beach:** cistern and catchment, AROME, and the Phase 3 tracker.
- **Home Assistant:** published to Beach HA's own MQTT broker as `sensor.beach_*`. Stage 1 publishes the 24 h forecast and its mode. The Nevis broker and Figtree HA are untouched.
- **Climate:** ERA5 for the cell at 36.25 °N, 75.75 °W, plus ENSO.

### Turning it on (Unraid)

1. **Settings:** create `/mnt/user/appdata/beach-forecast/config/` and copy `config/beach/settings.yaml` into it as `settings.yaml`.
2. **Home Assistant token:** in Beach HA, Profile → Security → create a long-lived token.
3. **MQTT login:** on Beach HA's broker (10.2.1.10), create a user for this service, e.g. a new login in the Mosquitto add-on.
4. **The stack's `.env`:** add the `BEACH_*` lines from `.env.example`:
   - `BEACH_HA_URL`, `BEACH_HA_TOKEN`;
   - `BEACH_LATITUDE` / `BEACH_LONGITUDE`, the exact position, kept out of the repo;
   - `BEACH_MQTT_HOST=10.2.1.10` and the login;
   - and add `beach` to `COMPOSE_PROFILES`, e.g. `COMPOSE_PROFILES=mqtt,beach`.
5. **Update the stack.** Two new containers start, `beach` and `beach-web` (port `BEACH_WEB_PORT`, default 8098). The `beach` database is created in the existing TimescaleDB on first start.

### Public pages (Cloudflare)

In Cloudflare Zero Trust → Networks → Tunnels → your tunnel → **Public hostnames**, add:

| Hostname | Service |
|---|---|
| `nevis.hireclan.org` | `http://<unraid-ip>:8099` (the Nevis web port) |
| `beach.hireclan.org` | `http://<unraid-ip>:8098` |

Cloudflare creates the DNS records itself. Keep `forecast.hireclan.org` as it is until links have moved over. Each page links to the other (`web.links` in each site's settings).

## How Phase 0 works

```
Figtree HA ──REST history──► backfill ─┐
           └─WebSocket──────► live ────┼─► observation (native cadence)
                                       └─► ingest_coverage (known-complete intervals)
Open-Meteo (5 models, separately) ──hourly──► forecast_run + forecast_value (as issued, raw kept)
                          rollup every 15 min ──► obs_hourly (canonical units, complete flag)
                                                   │
                               forecast_obs_pairs view ◄┘  ← one query, any lead time
                                                   │
                       verify: persistence · climatology · raw models ──► weekly report
```

Design choices worth knowing:

- **Issue time is `fetched_at`.** That is when we had the forecast and could have acted on it. `model_init_time` is stored too, when Open-Meteo's metadata gives it, but lead times never depend on it. Every hourly fetch is stored, even an unchanged one, because the same numbers fetched an hour later are a shorter-lead forecast.
- **Coverage is tracked explicitly.** HA records only on change, so "no rows" can't tell "nothing changed" from "we weren't listening". `ingest_coverage` records when ingest was known complete. Gap reports and the `complete` flag on hourly data come from it. Only complete hours are scored.
- **Live ingest uses `subscribe_trigger`** on a state trigger rather than `subscribe_events`, so only the configured entities cross the VPN. After each reconnect it subscribes first and then backfills from the last known-good moment, so nothing is lost at the seam.
- **Observations are stored in HA's own units** and converted on read. An unknown unit is an error, never a pass-through.
- **The catchment ratio is an estimate** and is labelled as one. It is computed per storm and as a rolling median, plus a regression once there are 5 storms. The regression's intercept is roughly the first-flush loss. Storms where the cistern neared full are excluded, because overflow would bias the ratio low.

## Deploying on Unraid (Beach)

Every push to `main` builds the image and publishes it to `ghcr.io/rickxxrolling/nevis-forecast`.

1. **Pull access.** The repository is private, so its package is too. On the Unraid terminal, log in once with a GitHub personal access token (classic) that has `read:packages`:
   ```bash
   docker login ghcr.io -u RICKxxROLLING
   ```
2. **Files on the array:**
   ```bash
   mkdir -p /mnt/user/appdata/nevis-forecast/{config,data,pg}
   ```
   Put `settings.yaml` (from `config/`) into `/mnt/user/appdata/nevis-forecast/config/` before the first start. Otherwise Docker creates a directory in its place.
3. **Stack:** install the *Docker Compose Manager* plugin and add a stack named `nevis-forecast`. Paste in `docker-compose.yml`, and paste `.env.example` as the env file with real values filled in: `HA_TOKEN`, `POSTGRES_PASSWORD`, `NEVIS_LATITUDE`/`NEVIS_LONGITUDE`, `HA_URL` over the VPN.
4. **First run:**
   ```bash
   docker compose run --rm nevis check-entities
   docker compose run --rm nevis init-db
   docker compose run --rm nevis backfill --days 10
   docker compose up -d
   ```
5. **Updating:** `docker compose pull && docker compose up -d`. For a fixed version, set `NEVIS_TAG=sha-<commit>`. The `settings.yaml` on the array is your own copy, and an image upgrade doesn't touch it. When a release adds sections, the service logs `settings.yaml is older than this image: missing …` at CRITICAL, and the web page shows a banner. Merge the new sections in by hand, or, if you haven't customised the file, replace it with the image's copy and restart:
   ```bash
   docker run --rm --entrypoint cat ghcr.io/rickxxrolling/nevis-forecast:latest /app/config/settings.yaml > /mnt/user/appdata/nevis-forecast/config/settings.yaml
   ```

### MQTT (Phase 1 entities in Figtree HA)

The service publishes via MQTT discovery when `MQTT_HOST` is set in `.env`. Without it, the nowcast still runs, is stored and is shown on the web page.

- **If you already run a broker on Unraid**, set `MQTT_HOST`, `MQTT_USERNAME` and `MQTT_PASSWORD` to point at it.
- **Bundled broker:**
  ```bash
  mkdir -p /mnt/user/appdata/nevis-forecast/mosquitto/{config,data}
  cp config/mosquitto.conf /mnt/user/appdata/nevis-forecast/mosquitto/config/   # or paste it from the repo
  docker run --rm -v /mnt/user/appdata/nevis-forecast/mosquitto/config:/mosquitto/config eclipse-mosquitto:2.0.20 \
    mosquitto_passwd -c -b /mosquitto/config/passwd nevis '<password>'
  docker compose -p "$P" --profile mqtt up -d
  ```
  Then set `MQTT_HOST=mosquitto` and the same password in `.env`.
- **In Figtree HA**, add the MQTT integration pointing at `<unraid-ip>:1883` over the VPN, with the same user. The *Nevis forecast* device appears with these entities: `sensor.nevis_rain_prob_1h`/`_2h`/`_3h`, `sensor.nevis_expected_rain_3h`, `sensor.nevis_expected_catch_3h` (unavailable until a catchment ratio exists), `binary_sensor.nevis_rain_imminent`, `sensor.nevis_forecast_rain_24h` (raw model median, *uncorrected*), `sensor.nevis_rain_today` (rest of today) and `sensor.nevis_rain_tomorrow` (the model median by local day, as on the site's day cards; the `daily_rain` attribute lists the next five days with the models' range), and the diagnostics `sensor.nevis_nowcast_age` and `sensor.nevis_catchment_ratio`. A last-will makes all of them `unavailable` when the service or the link dies. Don't drive an automation from `rain_imminent` until the weekly report shows the nowcast beating persistence at 1 h.

### Rain in the next 10 minutes (phone alerts)

Every 2 minutes the service checks for rain at the house in the next 10 minutes and publishes `binary_sensor.<prefix>_rain_soon` (the alert), `sensor.<prefix>_rain_prob_10min` and `sensor.<prefix>_minutes_until_rain`. The minutes sensor is unknown when no rain is expected, not 0. The alert turns on at a 60% chance (`nowcast.imminent.alert_probability`) or when rain starts at the house. It stays on for at least 15 minutes and turns off only once the chance falls below 40%, so one shower rings the phone once. On Nevis, while Météo-France's radar is current, the radar alone decides and the alert turns on at 50% and off below 30% (`radar_decides`, `radar_alert_probability`); the satellite and station layers are only shown, because they rang mostly for nothing. They take over when the radar is out of date. If the checks stop, the entities expire to `unavailable` within 10 minutes.

- **Beach**: the newest MRMS radar frame (one every 2 minutes, ~2–4 minutes late), carried along the tracked motion, plus the Tempest's own rain rate. This is a real radar nowcast.
- **Nevis**: no radar. It relies on showers falling on the nearby stations (Pond Hill, ISAINT9262, ISAINTTH45), carried downwind at the trade-wind speed, plus the last satellite nowcast. That gives a few to ~15 minutes' warning when a shower crosses a station first, and nothing when it doesn't, so expect misses.

The page shows the current chance in the *Right now* banner. Under *The next few hours → Show the numbers* it says which sources are in play and, once there is history, how many alerts were followed by rain and how much notice there was.

A phone alert in Home Assistant (Settings → Automations → ⋮ → Edit in YAML). Replace the notify service with your phone's:

```yaml
alias: Rain in the next 10 minutes
triggers:
  - trigger: state
    entity_id: binary_sensor.beach_rain_soon      # or binary_sensor.nevis_rain_soon
    from: "off"
    to: "on"
conditions: []
actions:
  - action: notify.mobile_app_your_phone
    data:
      title: >-
        {{ 'Raining now' if state_attr('binary_sensor.beach_rain_soon', 'reason') == 'raining now'
           else 'Rain in the next 10 minutes' }}
      message: >-
        {% set m = states('sensor.beach_minutes_until_rain') %}
        {{ states('sensor.beach_rain_prob_10min') }}% chance{{ ', in about ' ~ m ~ ' min' if m not in ['unknown', 'unavailable'] else '' }}.
mode: single
```

### Home Assistant side (Figtree)

- Create a **long-lived access token** for a non-admin user.
- Build **daily rain** as a `utility_meter` with a daily cycle over the Tempest precipitation sensor. The core WeatherFlow integration's precipitation sensor is a 1-minute accumulation, not a total. Point `rain_today` in `settings.yaml` at the meter.
- Keep the recorder's `purge_keep_days` at 10 or more, so a long VPN outage can still be backfilled.

## Commands

| command | does |
|---|---|
| `nevis check-entities` | confirms every configured entity exists and shows its unit; lists all missing ones at once |
| `nevis init-db` | applies the schema (idempotent) |
| `nevis backfill --days N` | pulls HA history (idempotent; safe to re-run) |
| `nevis log-forecasts` | runs one round of Open-Meteo fetches |
| `nevis log-arome` | stores the newest complete AROME-Antilles run, if not stored yet |
| `nevis rollup --days N` | recomputes hourly observations |
| `nevis catchment` | recomputes the catchment ratio estimate and compares it with the dashboard's 1373 gal/in guess |
| `nevis gaps [--days 14]` | gap report; exits 2 if more than 1% is missing |
| `nevis quality [--days N]` | recomputes station data-quality flags (stuck sensors, impossible values, rain no other gauge or the radar saw, missed rain, a week far off the other gauges) and prints each station's health; flagged hours are left out of every score and of MOS |
| `nevis verify [--days 90]` | scores persistence, climatology and each raw model; writes Markdown and HTML |
| `nevis nowcast` | one Phase 1 cycle: fetch new GOES frames, nowcast, store (no MQTT); prints the probabilities |
| `nevis goes-record --start T --frames N --out DIR` | records cut-down GOES-format frames of the domain as offline test fixtures |
| `nevis run` | runs the service: live ingest, scheduled jobs, and the nowcast every 10 min |
| `nevis web [--demo]` | serves the web page, JSON API and `/health` on port 8080; `--demo` uses synthetic data and no database |

## Web page

The `nevis-web` container serves `http://<unraid>:8080`. It's built for checking whether the system works, not for looks:

- **Health tiles:** forecast freshness, the Home Assistant feed, 14-day data coverage against the 99% target, and the catchment estimate (or why it isn't available).
- **Rain over the next 4 days:** the median of the five models, with the range across them shown as a band. It's labelled as raw and uncorrected, and every model shows how long ago it was fetched. A line above the chart states the current day-ahead skill against the baselines, or that the forecast is not yet scored.
- **Day cards** (front page): each coming day's rain. Click a day to open its timing: four 6-hour parts of the day, then an hour-by-hour chart marked as a rough guide, because the models rarely agree on the exact hour.
- **Daily totals by model**, as a chart or a table.
- **Phase 3 gate tracker:** progress toward the plan's gate (182 complete days, 60 in each season, 30 rain days), and the evidence so far:
  - whether AROME-Antilles beats the best global model on the day-ahead total, on the same days, with a 95% bootstrap interval so noise isn't read as signal
  - each model's forecast ÷ observed: a large, steady under-forecast is what Phase 2 fixes cheaply
  - how differently rain falls at the two stations

  The verdict is a lean (too early, leaning away, leaning toward) and can't say "open" until Phase 2 exists, because a 1 km model must beat the corrected forecast.
- **Run-to-run convergence:** for today, tomorrow and the day after, how each model's total for that day has changed with every hourly fetch over the last 3 days. It's labelled *settled*, *still shifting* or *unsettled*: settled means no model moved more than max(1 mm, 25% of the median) in 24 h. This shows stability, not accuracy, because a model can settle on the wrong answer.
- **The last 7 days:** observed rain against what the models said at least 24 h ahead. Hours that weren't fully observed are shaded, never drawn as dry.
- **Scores against baselines** for each window, with persistence and climatology on the same cases and a verdict for each model.
- **Links to the weekly reports.**

A banner says whenever observations come from a nearby station rather than the house.

The page also has a **Nowcast** section: the chance of rain in the next 1, 2 and 3 h at the house and at each station, whether it's current, a 2-hour satellite loop with motion arrows and island labels, the last 24 h of issued probabilities with stale periods shaded, and the bandwidth used per frame.

`GET /health` returns 200 only when the database is reachable, a forecast was fetched within 2 h, live HA ingest confirmed data within 10 min, and the nowcast is current (newest satellite frame no older than 35 min). Otherwise it returns 503 with the reason. Point Uptime Kuma at Figtree to it. The API is browsable at `/api/docs`.

### Public page (Cloudflare Tunnel)

The page is read-only: every endpoint is a GET, the container mounts `/data` read-only, and with the read-only login below the database refuses any write from it as well. A Cloudflare Tunnel from Unraid gives it a public hostname without forwarding ports or opening anything on the router.

**What internet visitors see.** Cloudflare marks every request it proxies with a `Cf-Connecting-Ip` header, and those requests get a redacted view:
- the house position rounded to 0.01° (about 1 km)
- no raw error text, which can contain internal addresses
- no Home Assistant entity IDs
- no `/api/docs`
- a `noindex` header, so search engines stay away

The LAN, the VPN and Uptime Kuma keep the full diagnostic view on `http://<unraid-ip>:8080`. To redact for everyone, set `web: {public: always}` in `settings.yaml`.

1. **Read-only login.** In the stack's `.env`, uncomment `NEVIS_WEB_DB_USER=nevis_web` and set `NEVIS_WEB_DB_PASSWORD` to a new password. **Update Stack**: the service creates the login on start (or run `docker compose -p "$P" run --rm nevis init-db`), and `nevis-web` then connects with it.
2. **Tunnel.** In the Cloudflare dashboard, go to *Zero Trust → Networks → Tunnels → Create a tunnel → Cloudflared*. Name it `nevis-beach`, and copy the token from the install command (the long string after `--token`) into `.env` as `CLOUDFLARE_TUNNEL_TOKEN`.
3. **Public hostname.** In the same tunnel, add a public hostname, for example `rain.<your-domain>`, with service **HTTP** and URL **`nevis-web:8080`**.
4. **Start it:**
   ```bash
   docker compose -p "$P" --profile tunnel up -d
   ```
   The tunnel's status in the dashboard turns *Healthy*.
5. **Optional, to restrict who can see it:** go to *Zero Trust → Access → Applications → Add → Self-hosted*, use the same hostname, and add a policy that allows your email addresses (one-time PIN). Without it, anyone with the link can see the redacted page.

Use a tunnel on Unraid rather than adding a hostname to the Cloudflared add-on on Figtree HA. That route would carry every page view over Figtree's internet connection and the VPN.

To work on the page without a database:

```bash
nevis web --demo --port 8765
```

Exit code `3` from `run` means the disk is low or full, which stops the service on purpose. Home Assistant problems (missing entities, a rejected token, the VPN down) do **not** stop it: they are logged at CRITICAL, recorded under `ha_live` in `/data/status.json`, and retried every 10 minutes, while forecast logging carries on.

Example query for pairs at a 24 h lead:

```sql
SELECT model, issued_at, valid_time, forecast, observed
FROM forecast_obs_pairs
WHERE variable = 'precipitation' AND lead_hours BETWEEN 23.5 AND 24.5 AND observed_complete;
```

## Development

```bash
python -m venv .venv && .venv/Scripts/pip install -e ".[dev]"
pytest
```

Set `NEVIS_TEST_DSN` to run the database tests against a TimescaleDB instance.

## Open items

1. Put the house coordinates in the Unraid `.env` (`NEVIS_LATITUDE`/`NEVIS_LONGITUDE`); they stay out of the repo. The roof catchment area is still unknown.
2. Install the Tempest and the cistern gauge at Figtree. Then uncomment their entries, confirm the IDs with `nevis check-entities`, and switch `pairing` to the house keys.
3. **Second station ISAINTTH45** (Paradise Estate, 6 km NW of the house, 36 m, leeward) has been in Figtree HA since 2026-11-11 under the `pws2_*` keys. The weekly report scores the models and the nowcast at it in separate tables. Its HA history only starts that day, so the gap report measures it from its first reading and marks it as new.
   **Third station ISAINTGE361** (Pond Hill, a Davis Vantage Pro2 about 1.2 km north of the house, 954 ft) has been in Figtree HA since 2026-11-11 under the `pws3_*` keys, with pressure left out because it reports a sea-level-corrected value. It's the closest gauge to the house. If it proves reliable over 2–4 weeks, switch `pairing.precipitation` to `pws3_rain_today`, so scores mean rain about 1 km from the house. Do it before December, because the gate's day count restarts with the scored gauge.
   **Fourth station ISAINT11995** ("Nevis Cottage", a Vevor 7-in-1 about 2 km SW of Pond Hill and about 1 km from the house, 594 ft) has reported to WU since 2026-11-18 and has been in Figtree HA since 2026-12-13 under the `pws4_*` keys, with pressure left out (sea-level-corrected, like Pond Hill's). Over 18 Nov–13 Dec its daily rain tracked Pond Hill (correlation 0.82, about 1.2x the amount) and compared with the radar as Pond Hill does. From 2026-12-16 it is the scored station (`pairing` in `settings.yaml`: rain, temperature and humidity), at Riley's call, until the house station is online; Pond Hill and the others stay scored in their own tables. To move scoring to the house station, point those `pairing` lines at its keys.
   **House Tempest** (WeatherFlow, Figtree HA entities `sensor.weather_station_*`) was added on 2026-12-18 and is logged under the keys `rain_rate` (rain, integrated by this service as on Beach), `rain_today` (a daily total built in Figtree HA for the catchment), `temperature`, `humidity`, `pressure`, `wind_speed`, `wind_direction`, `solar_radiation`, `precip_type` and `lightning_*`. Its rain rate feeds the rain-soon alert's "raining now" and its wind feeds the nearcast's steering. Scoring stays on ISAINT11995 until it has a few weeks of history. Its daily total sometimes resets in the afternoon after rain; the ingest's reset handling counts that correctly.
4. **Calibrate the rain proxy and the warm-shower layers** against the Tempest once it exists: `nowcast.proxy`, then `nowcast.background` (prior, cloud thresholds, multiplier) and `nowcast.nearcast`. Bump each one's `version` when you do.
5. Phase 1 acceptance: 14 days unattended, then beating persistence and climatology on CSI at 1 h and 2 h. Until then, the entities are informational only.
6. Phase 0 acceptance is still pending: 14 consecutive days under 1% missing, from the gap report.
7. Point Uptime Kuma at Figtree (already installed there as an add-on) to `/health`. Email for the weekly report isn't built yet.
