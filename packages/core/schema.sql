-- Nevis forecast schema. Idempotent: safe to apply on every start.
-- All timestamps are timestamptz and written as UTC.

CREATE EXTENSION IF NOT EXISTS timescaledb;

------------------------------------------------------------------------------
-- Observations
------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS obs_series (
    series_id   serial PRIMARY KEY,
    source      text NOT NULL,              -- e.g. 'ha:figtree'
    key         text NOT NULL,              -- settings.yaml entity key
    entity_id   text NOT NULL,
    kind        text NOT NULL CHECK (kind IN ('instant', 'daily_total', 'event', 'rate')),
    quantity    text NOT NULL,
    unit        text,                       -- as HA reports it; converted on read
    UNIQUE (source, entity_id)
);

-- Native cadence: one row per HA state change. `value` is NULL when the
-- state was unavailable/unknown/non-numeric; the raw state is then kept so
-- outages are visible rather than silently missing.
CREATE TABLE IF NOT EXISTS observation (
    series_id   int NOT NULL REFERENCES obs_series (series_id),
    ts          timestamptz NOT NULL,
    value       double precision,
    state       text,
    ingested_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (series_id, ts)
);
SELECT create_hypertable('observation', 'ts',
                         chunk_time_interval => INTERVAL '30 days',
                         if_not_exists => TRUE);

-- Intervals during which ingest is known complete: a live WebSocket session,
-- or a successful backfill. HA records on change, so "no rows" alone cannot
-- distinguish "nothing changed" from "we were not listening"; this can.
CREATE TABLE IF NOT EXISTS ingest_coverage (
    coverage_id bigserial PRIMARY KEY,
    source      text NOT NULL,
    method      text NOT NULL CHECK (method IN ('live', 'backfill')),
    start_ts    timestamptz NOT NULL,
    end_ts      timestamptz NOT NULL CHECK (end_ts >= start_ts),
    recorded_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ingest_coverage_source_end ON ingest_coverage (source, end_ts);

-- Hourly rollup in canonical units, keyed by the END of the hour so it lines
-- up with Open-Meteo's hourly sums (valid_time = end of accumulation period).
-- daily_total kinds are summed increments; instant kinds are means.
-- `complete` is true only if ingest_coverage spans the whole hour.
CREATE TABLE IF NOT EXISTS obs_hourly (
    key         text NOT NULL,
    hour_end    timestamptz NOT NULL,
    value       double precision,
    unit        text NOT NULL,
    n_samples   int NOT NULL,
    complete    boolean NOT NULL,
    computed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (key, hour_end)
);

------------------------------------------------------------------------------
-- Forecasts as issued. The most important table in the project.
--
-- `fetched_at` is when the forecast became available to us — the honest
-- issue time for lead-time purposes, because it is when a decision could
-- have been made. `model_init_time` is recorded when known, for analysis.
-- Every fetch is stored, even if unchanged from the previous one: the same
-- numbers fetched an hour later are a shorter-lead forecast.
------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS forecast_run (
    run_id          bigserial PRIMARY KEY,
    provider        text NOT NULL,          -- 'open-meteo'
    model           text NOT NULL,          -- 'ecmwf_ifs025', never 'best_match'
    latitude        double precision NOT NULL,
    longitude       double precision NOT NULL,
    fetched_at      timestamptz NOT NULL,
    model_init_time timestamptz,
    grid_latitude   double precision,       -- grid cell the provider actually used
    grid_longitude  double precision,
    grid_elevation  double precision,
    response_sha256 text NOT NULL,
    raw_gz          bytea,                  -- gzipped response, for reprocessing
    UNIQUE (provider, model, latitude, longitude, fetched_at)
);
CREATE INDEX IF NOT EXISTS forecast_run_model_fetched ON forecast_run (model, fetched_at);

CREATE TABLE IF NOT EXISTS forecast_value (
    run_id      bigint NOT NULL REFERENCES forecast_run (run_id),
    variable    text NOT NULL,
    valid_time  timestamptz NOT NULL,
    value       double precision,
    PRIMARY KEY (run_id, variable, valid_time)
);
SELECT create_hypertable('forecast_value', 'valid_time',
                         chunk_time_interval => INTERVAL '30 days',
                         if_not_exists => TRUE);

-- Station data-quality flags (verify/quality.py): one row per flagged key,
-- hour and check. A flagged hour reads back as incomplete everywhere.
CREATE TABLE IF NOT EXISTS obs_qc_flag (
    key         text NOT NULL,
    hour_end    timestamptz NOT NULL,
    flag        text NOT NULL,
    detail      text,
    computed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (key, hour_end, flag)
);
CREATE INDEX IF NOT EXISTS obs_qc_flag_hour ON obs_qc_flag (hour_end);

-- Which forecast variable pairs with which observation key. Loaded from
-- settings.yaml `pairing` on start.
CREATE TABLE IF NOT EXISTS variable_pairing (
    variable    text PRIMARY KEY,
    obs_key     text NOT NULL
);

-- Forecast/observation pairs at any lead time, one query:
--   SELECT * FROM forecast_obs_pairs
--   WHERE variable = 'precipitation' AND lead_hours BETWEEN 23 AND 25;
CREATE OR REPLACE VIEW forecast_obs_pairs AS
SELECT r.provider,
       r.model,
       r.fetched_at                                            AS issued_at,
       r.model_init_time,
       v.variable,
       v.valid_time,
       v.valid_time - r.fetched_at                             AS lead,
       EXTRACT(EPOCH FROM (v.valid_time - r.fetched_at)) / 3600 AS lead_hours,
       v.value                                                 AS forecast,
       o.value                                                 AS observed,
       o.unit                                                  AS unit,
       o.complete AND NOT EXISTS (SELECT 1 FROM obs_qc_flag f
                                  WHERE f.key = o.key AND f.hour_end = o.hour_end)
                                                               AS observed_complete,
       r.run_id
FROM forecast_value v
JOIN forecast_run r     ON r.run_id = v.run_id
JOIN variable_pairing p ON p.variable = v.variable
LEFT JOIN obs_hourly o  ON o.key = p.obs_key AND o.hour_end = v.valid_time;

------------------------------------------------------------------------------
-- Catchment ratio — an ESTIMATE, labelled as such everywhere it surfaces.
------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS catchment_event (
    event_start   timestamptz PRIMARY KEY,
    event_end     timestamptz NOT NULL,
    rain_in       double precision NOT NULL,
    caught_gal    double precision NOT NULL,
    ratio_gal_per_in double precision,
    excluded      boolean NOT NULL,
    exclude_reason text,
    computed_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS catchment_estimate (
    computed_at        timestamptz PRIMARY KEY,
    rolling_median_gal_per_in double precision,
    n_events           int NOT NULL,
    regression_slope_gal_per_in double precision,
    regression_intercept_gal    double precision,   -- ≈ first-flush loss, negative
    method             text NOT NULL
);

------------------------------------------------------------------------------
-- Phase 1: GOES frames and nowcasts
------------------------------------------------------------------------------

-- One row per satellite frame read. bytes_read is the bandwidth actually
-- used (plan §5 acceptance: < 5 MB per frame, measured and logged). The
-- point values are kept forever: they are what the rain proxy will be
-- calibrated on once the Tempest exists.
CREATE TABLE IF NOT EXISTS goes_frame (
    scan_start    timestamptz PRIMARY KEY,
    frame_time    timestamptz NOT NULL,      -- when the scan crossed the domain
    source        text NOT NULL,
    object_key    text NOT NULL,
    satellite     text NOT NULL,
    band          int NOT NULL,
    bytes_read    bigint NOT NULL,
    read_seconds  double precision NOT NULL,
    valid_fraction double precision NOT NULL,
    tb_house_k    double precision,
    tb_min_house_k double precision,          -- coldest top within the point radius
    tb_obs_k      double precision,
    fetched_at    timestamptz NOT NULL DEFAULT now()
);

-- Every nowcast run, including stale and dry ones, so the record shows when
-- the system could not forecast as well as what it said.
CREATE TABLE IF NOT EXISTS nowcast_run (
    run_id        bigserial PRIMARY KEY,
    issued_at     timestamptz NOT NULL,
    frame_time    timestamptz,
    status        text NOT NULL CHECK (status IN ('ok', 'dry', 'stale', 'insufficient')),
    method        text,
    n_frames      int NOT NULL,
    step_minutes  int NOT NULL,
    wet_fraction  double precision,
    motion        jsonb,
    detail        text,
    proxy_version text NOT NULL,
    engine_version text NOT NULL,
    UNIQUE (issued_at)
);
CREATE INDEX IF NOT EXISTS nowcast_run_issued ON nowcast_run (issued_at DESC);

-- Per point, the whole ensemble at native steps: rain in mm per step,
-- members × steps. Any window can be recomputed from it later, which is
-- what lets verification line runs up with clock hours.
CREATE TABLE IF NOT EXISTS nowcast_point (
    run_id        bigint NOT NULL REFERENCES nowcast_run (run_id) ON DELETE CASCADE,
    point         text NOT NULL,             -- 'house' or a station name
    valid_end     timestamptz[] NOT NULL,
    member_mm     real[][] NOT NULL,
    PRIMARY KEY (run_id, point)
);

-- Warm-shower layers (2026-11-12): what each run was made of. member_mm is
-- the forecast (satellite + layers); sat_member_mm the satellite part alone,
-- so the scores can show whether the layers help.
ALTER TABLE nowcast_run ADD COLUMN IF NOT EXISTS layers jsonb;

-- 2026-11-14: rate sensors (rain intensity), rolled up by time integral.
ALTER TABLE obs_series DROP CONSTRAINT IF EXISTS obs_series_kind_check;
ALTER TABLE obs_series ADD CONSTRAINT obs_series_kind_check
    CHECK (kind IN ('instant', 'daily_total', 'event', 'rate'));

-- Multi-year climate context (2026-11-12): a long daily rain record for the
-- Nevis area (ERA5, 1991–) and climate indices such as the ONI.
CREATE TABLE IF NOT EXISTS climate_daily (
    source      text NOT NULL,
    day         date NOT NULL,
    precip_mm   double precision NOT NULL,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source, day)
);
-- Phase 2 MOS (2026-11-18): every training attempt, promoted or not. A
-- promoted model's artefact (path) is never overwritten.
CREATE TABLE IF NOT EXISTS mos_model (
    version     text PRIMARY KEY,
    trained_at  timestamptz NOT NULL,
    n_cases     int NOT NULL,
    promoted    boolean NOT NULL,
    path        text,
    reason      text,
    metrics     jsonb
);
CREATE INDEX IF NOT EXISTS mos_model_recent ON mos_model (trained_at DESC);

-- Rain in the next few minutes (2026-11-18): every check, for alert scores.
CREATE TABLE IF NOT EXISTS soon_check (
    issued_at     timestamptz PRIMARY KEY,
    status        text NOT NULL,
    prob          double precision,
    minutes_until double precision,
    raining_now   boolean NOT NULL DEFAULT false,
    alert         boolean NOT NULL DEFAULT false,
    layers        jsonb
);

-- Auto-calibration fits (2026-11-13), adopted or not, for the record.
CREATE TABLE IF NOT EXISTS calibration_fit (
    fit_id        bigserial PRIMARY KEY,
    fitted_at     timestamptz NOT NULL,
    window_h      int NOT NULL,
    method        text NOT NULL,
    adopted       boolean NOT NULL,
    n             int NOT NULL,
    n_wet         int NOT NULL,
    params        jsonb,
    brier_raw     double precision,
    brier_calibrated double precision,
    detail        jsonb
);
CREATE INDEX IF NOT EXISTS calibration_fit_recent ON calibration_fit (window_h, fitted_at DESC);

CREATE TABLE IF NOT EXISTS climate_index (
    name        text NOT NULL,              -- e.g. 'oni'
    year        int NOT NULL,
    season      text NOT NULL,              -- 'DJF', 'JFM', … for the ONI
    value       double precision NOT NULL,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (name, year, season)
);
ALTER TABLE nowcast_point ADD COLUMN IF NOT EXISTS sat_member_mm real[][];

-- Phase 3 trial (2026-11-23): the home-run WRF 1 km model's rain map for
-- the page, one row per cycle, written from the PC. rain_u8 is gzipped
-- uint8 (hours × rows × cols, square-root scale: 254 = 100 mm in the hour);
-- terrain_gz gzipped float32 metres (rows × cols); land_gz gzipped bool.
CREATE TABLE IF NOT EXISTS wrf_field (
    cycle         timestamptz PRIMARY KEY,
    issued_at     timestamptz NOT NULL,
    model         text NOT NULL,
    bounds        jsonb NOT NULL,
    step_deg      double precision NOT NULL,
    shape         int[] NOT NULL,
    valid_end     timestamptz[] NOT NULL,
    rain_u8       bytea NOT NULL,
    terrain_gz    bytea NOT NULL,
    land_gz       bytea NOT NULL,
    detail        jsonb
);

-- WRF downscale grids (2026-11-30): extra 1 km rain maps run after the
-- forecast (Guadeloupe), for verification against the Météo-France radar
-- and gauges only. Same encoding as wrf_field; one row per cycle and model.
CREATE TABLE IF NOT EXISTS wrf_verify_field (
    cycle         timestamptz NOT NULL,
    model         text NOT NULL,
    issued_at     timestamptz NOT NULL,
    bounds        jsonb NOT NULL,
    step_deg      double precision NOT NULL,
    shape         int[] NOT NULL,
    valid_end     timestamptz[] NOT NULL,
    rain_u8       bytea NOT NULL,
    terrain_gz    bytea NOT NULL,
    land_gz       bytea NOT NULL,
    detail        jsonb,
    PRIMARY KEY (cycle, model)
);
