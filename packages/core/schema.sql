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
    kind        text NOT NULL CHECK (kind IN ('instant', 'daily_total', 'event')),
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
       o.complete                                              AS observed_complete,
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
