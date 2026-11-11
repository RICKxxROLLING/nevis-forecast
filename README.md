# nevis-forecast

Hyperlocal rain forecasting for Figtree House, Nevis, and the verification needed to prove whether it works.

Global models see Nevis as one grid cell, often as open ocean, and there is no usable radar. This project logs what the models say, measures what actually falls (Tempest and cistern), and scores every forecast against baselines. The full plan is in [`docs/PLAN.md`](docs/PLAN.md).

## The weakness this design has, stated plainly

**The forecast is unavailable at Figtree exactly when the WAN or VPN drops, which is during the storm it was built for.** Compute runs at Beach and Figtree receives small JSON over the link. Mitigations now: availability topics with a last-will, so Home Assistant shows `unavailable` rather than a stale forecast, plus automatic backfill when the link returns. The real fix is a GOES HRIT receiver at Figtree (plan §9).

## Status

| Phase | State |
|---|---|
| 0: observation spine, forecast log, baselines, gap report | **built, not yet deployed** |
| 1: GOES nowcast | not started |
| 2: MOS | not started |
| 3: WRF | gated; probably never |

What has been checked and what hasn't:

- Unit tests (33) pass, covering resets and noise in daily totals, hourly rollup completeness, coverage gaps, an expired-token error, clock skew, per-model failure isolation, no-leakage climatology, scores, and catchment-ratio recovery with overflow exclusion.
- The live Open-Meteo API was exercised for all 5 configured models (2026-11-11). All returned 96 h of complete hourly data, about 1.7 KB gzipped per fetch.
- The database integration tests (idempotent backfill, the pairs-by-lead query) only run where TimescaleDB is available. CI runs them on every push.
- **Interim observations come from a nearby weather station.** As of 2026-11-11 Figtree HA has no Tempest and no cistern gauge. Until they're installed, rain, wind, pressure, humidity and temperature come from the Weather Underground station ISAINT9262. That station is not the house, so its scores mean "rain near Figtree". The catchment ratio needs the house gauges and skips itself until they exist. The Tempest and cistern entries are already in `settings.yaml`, commented out.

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
5. **Updating:** `docker compose pull && docker compose up -d`. For a fixed version, set `NEVIS_TAG=sha-<commit>`.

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
| `nevis rollup --days N` | recomputes hourly observations |
| `nevis catchment` | recomputes the catchment ratio estimate and compares it with the dashboard's 1373 gal/in guess |
| `nevis gaps [--days 14]` | gap report; exits 2 if more than 1% is missing |
| `nevis verify [--days 90]` | scores persistence, climatology and each raw model; writes Markdown and HTML |
| `nevis run` | runs the service: live ingest plus scheduled jobs |
| `nevis web [--demo]` | serves the web page, JSON API and `/health` on port 8080; `--demo` uses synthetic data and no database |

## Web page

The `nevis-web` container serves `http://<unraid>:8080`. It's built for checking whether the system works, not for looks:

- **Health tiles:** forecast freshness, the Home Assistant feed, 14-day data coverage against the 99% target, and the catchment estimate (or why it isn't available).
- **Rain over the next 4 days:** the median of the five models, with the range across them shown as a band. It's labelled as raw and uncorrected, and every model shows how long ago it was fetched. A line above the chart states the current day-ahead skill against the baselines, or that the forecast is not yet scored.
- **Daily totals by model**, as a chart or a table.
- **The last 7 days:** observed rain against what the models said at least 24 h ahead. Hours that weren't fully observed are shaded, never drawn as dry.
- **Scores against baselines** for each window, with persistence and climatology on the same cases and a verdict for each model.
- **Links to the weekly reports.**

A banner says whenever observations come from a nearby station rather than the house.

`GET /health` returns 200 only when the database is reachable, a forecast was fetched within 2 h, and live HA ingest confirmed data within 10 min. Otherwise it returns 503 with the reason. Point Uptime Kuma at Figtree to it. The API is browsable at `/api/docs`.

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

1. Exact Figtree House coordinates (in `.env`), and roof catchment area.
2. Install the Tempest and the cistern gauge at Figtree. Then uncomment their entries, confirm the IDs with `nevis check-entities`, and switch `pairing` to the house keys.
3. Phase 0 acceptance is still pending: 14 consecutive days under 1% missing, from the gap report.
4. Point Uptime Kuma at Figtree to `/health`. Email for the weekly report isn't built yet.
