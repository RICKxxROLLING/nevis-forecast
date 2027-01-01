"""Configuration: one settings.yaml for everything site-specific, .env for secrets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Site(BaseModel):
    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str


class EntitySpec(BaseModel):
    key: str
    entity_id: str
    # rate: a rate sensor (e.g. rain intensity, mm/h); hourly values are its
    # time integral (mm), so a total never depends on a utility meter.
    kind: Literal["instant", "daily_total", "event", "rate"]
    quantity: str


class HomeAssistant(BaseModel):
    source_name: str = "ha:figtree"
    backfill_chunk_hours: int = 24
    max_clock_skew_seconds: float = 60
    reconnect_backfill_margin_minutes: int = 10
    entities: list[EntitySpec]
    reset_noise_tolerance: dict[str, float] = {}

    @field_validator("entities")
    @classmethod
    def _unique(cls, v: list[EntitySpec]) -> list[EntitySpec]:
        keys = [e.key for e in v]
        ids = [e.entity_id for e in v]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate entity key in home_assistant.entities")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate entity_id in home_assistant.entities")
        return v

    def by_key(self, key: str) -> EntitySpec:
        for e in self.entities:
            if e.key == key:
                return e
        raise KeyError(f"no entity with key {key!r} in settings.yaml")


class OpenMeteo(BaseModel):
    base_url: str
    models: list[str]
    hourly: list[str]
    forecast_days: int = 4
    fetch_minute: int = 7
    metadata_dirs: dict[str, str] = {}
    store_raw_response: bool = True

    @field_validator("models")
    @classmethod
    def _no_blend(cls, v: list[str]) -> list[str]:
        if "best_match" in v:
            raise ValueError("best_match is a blend; log each model separately")
        return v


class Arome(BaseModel):
    """Météo-France AROME Outre-Mer Antilles (see obs/arome.py)."""

    enabled: bool = True
    model: str = "arome_antilles"
    base_url: str = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
    domain: str = "ANTIL"
    resolution: str = "0025"
    package: str = "SP1"
    run_hours: list[int] = [0, 6, 12, 18]
    max_lead_h: int = 48
    # our variable name → GRIB short name. Rain alone is ~15 MB per run
    # (measured); each extra field adds ~15–20 MB per run.
    variables: dict[str, str] = {"precipitation": "tp"}
    check_minute: int = 37
    # How far back to look for the newest complete run. Météo-France
    # publishes each run 6.5–7 h after it starts (measured 2026-11-11), so the
    # newest complete run is 7–13 h old; older ones are never fetched.
    max_run_age_hours: float = 18
    workers: int = 8
    constants_url: str = ("https://static.data.gouv.fr/resources/champs-constant-1/20250217-090658/"
                          "constant-caraib0025.grib2")

    @field_validator("variables")
    @classmethod
    def _known(cls, v: dict[str, str]) -> dict[str, str]:
        from nevis_forecast.obs.arome import PARAMS

        bad = sorted(set(v.values()) - set(PARAMS))
        if bad:
            raise ValueError(f"arome.variables: unknown GRIB fields {bad}; known: {sorted(PARAMS)}")
        return v


class Window(BaseModel):
    name: str
    start_h: int = Field(ge=0)
    length_h: int = Field(gt=0)


class Calibration(BaseModel):
    """Auto-calibration of the nowcast's chances (verify/calibrate.py). Off
    until the gate's verification data exists; nothing to set meanwhile."""

    enabled: bool = True
    version: str = "platt-v1"
    # Only against the house's own gauge: never tuned to a station km away.
    require_key: str = "rain_today"
    lookback_days: int = 90
    min_cases: int = 500
    min_wet: int = 40
    holdout_fraction: float = 0.33
    # Adopt only if the check-period Brier score improves by at least this.
    min_improvement: float = 0.0


class Verification(BaseModel):
    rain_threshold_mm: float = 0.2
    windows: list[Window]
    climatology_prior_strength: float = 5
    reports_dir: str = "/data/reports"
    calibration: Calibration = Field(default_factory=Calibration)


class Catchment(BaseModel):
    # Off for a site with no cistern: no job, no catchment entities, no tile.
    enabled: bool = True
    event_dry_gap_hours: float = 3
    inflow_lag_hours: float = 2
    # Below this the first-flush diverter's fixed volume biases the ratio low.
    min_event_rain_in: float = 0.25
    rolling_events: int = 10
    # Unavailable until this many valid events exist.
    min_valid_events: int = 3
    # Events while any of these HA keys was "on" are excluded (cistern
    # overflowing; level reading held). Keys missing from settings are skipped.
    exclude_when_on: list[str] = ["cistern_overflowing", "cistern_level_held"]
    min_events_for_regression: int = 5
    usable_capacity_gal: float | None = None
    overflow_fraction: float = 0.98
    dashboard_guess_gal_per_inch: float | None = None


class Gaps(BaseModel):
    max_missing_fraction: float = 0.01
    default_days: int = 14


class Quality(BaseModel):
    """Station data-quality flags (verify/quality.py). A flagged hour is read
    back as incomplete, so nothing scores or learns from it."""

    enabled: bool = True
    # Hours re-checked each run; `nevis quality --days N` reaches further back.
    days: float = 3
    # An instant sensor with no change of value for this long is stuck.
    stuck_hours: float = Field(default=24, ge=6)
    # Plausible hourly values per quantity, in canonical units.
    ranges: dict[str, tuple[float, float]] = {
        "rain": (0, 120), "rain_rate": (0, 150), "temperature": (-40, 50), "percent": (1, 100),
        "pressure": (850, 1100), "speed": (0, 70), "angle": (0, 360),
    }
    # lone_wet: this much in an hour while every other gauge and the radar
    # were dry from an hour before to an hour after.
    lone_wet_mm: float = 5.0
    # missed: dry for three hours while every other gauge had at least this
    # and the radar over the gauge at least `missed_radar_mm`.
    missed_neighbour_mm: float = 2.0
    missed_radar_mm: float = 1.0
    # ratio: a gauge's total over `ratio_days` more than `ratio_band` times
    # off the median of all gauges (only once either reaches `ratio_min_mm`).
    ratio_days: int = Field(default=7, ge=3)
    ratio_min_mm: float = 10.0
    ratio_band: float = Field(default=3.0, gt=1)


class Storage(BaseModel):
    data_path: str = "/data"
    min_free_gb: float = 5
    warn_free_gb: float = 20


class Web(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    # /health fails when the newest forecast fetch is older than this.
    forecast_max_age_minutes: float = 120
    # A single model's newest run counts in the 24 h and daily totals until it
    # is this old. AROME-Antilles is stored once per 6 h run (~1 h of slack for
    # a late one, and one for a slow download), so the limit above, which is
    # about the hourly logger being alive, would drop it two hours in three.
    model_max_age_minutes: float = 480
    # /health fails when live HA ingest has not confirmed data for this long.
    ingest_max_age_minutes: float = 10
    # Scores on the page cover this many days, recomputed at most this often.
    score_days: int = 30
    score_cache_minutes: float = 30
    # Redacted view for visitors from the internet (see web/public.py):
    #   auto   — for requests that came through Cloudflare (Cf-Connecting-Ip)
    #   always — for everyone, LAN included
    #   never  — nobody (only if the page is never exposed)
    public: Literal["auto", "always", "never"] = "auto"
    # Page heading, and other sites' pages linked from it: [{name, url}].
    title: str = "Nevis forecast"
    # The loop on the page shows only this window of the nowcast domain (the
    # nowcast needs a wide area to see rain coming; the page wants the area
    # around the house). None shows the whole domain.
    loop_view: Domain | None = None
    # Map for the radar card, shipped in the package (coastline, terrain).
    geo_file: str = "nevis_geo.json"
    # The Phase 3 "is a 1 km model needed?" tracker (a Nevis question).
    gate_tracker: bool = True
    links: list[dict[str, str]] = []
    # The rain shown on the page as "observed" (the recent-rain chart and its
    # label). None: the scored gauge, pairing.precipitation. Set it to the
    # house gauge's key while scoring stays on a station with more history.
    observed_rain_key: str | None = None


class Station(BaseModel):
    """A rain gauge away from the house. The nowcast is computed at every
    station as well as at the house, and scored at the station whose rain
    key is the one verification uses — where the rain is actually measured."""

    name: str
    # Its daily-rain key in home_assistant.entities; None until the station
    # is in Home Assistant (the nowcast is still logged for it meanwhile).
    rain_key: str | None = None
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    elevation_m: float | None = None
    # Its wind keys in home_assistant.entities, for the station nearcast's
    # steering wind when the satellite has no low-cloud motion. Optional.
    wind_speed_key: str | None = None
    wind_direction_key: str | None = None
    # Its sensors that change every few minutes while it reports
    # (temperature, humidity, pressure, wind direction). An offline Weather
    # Underground station keeps showing its last values in HA, so when none
    # of these has changed for `stale_after_minutes`, the station's hours are
    # treated as unobserved rather than dry. Empty: no check.
    alive_keys: list[str] = []
    stale_after_minutes: int = Field(default=120, ge=30)


class Domain(BaseModel):
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    step_deg: float = 0.02


class Visible(BaseModel):
    """Daytime visible imagery (band 2, 0.64 µm, 0.5 km). It sees the shallow
    trade-wind cumulus the IR proxy cannot. Read from the CONUS sector, which
    covers Nevis and the water upwind and costs ~2.8 MB a sunlit frame for this
    domain (measured 2026-11-12; the full-disk file would be ~7 MB). Daylight
    only, so roughly 180 MB a day."""

    enabled: bool = True
    product: str = "ABI-L2-CMIPC"
    band: int = 2
    # Nevis and ~90 km of the water upwind (east), 1 km pixels. The CONUS
    # sector ends at ~61.7 W here (measured 2026-11-13), so the strip stops
    # at 61.75 W; the IR low-cloud test covers the sea beyond.
    domain: Domain = Domain(lat_min=16.85, lat_max=17.45, lon_min=-63.0, lon_max=-61.75, step_deg=0.01)
    cadence_minutes: int = 10
    max_bytes_per_frame: int = 4_000_000
    # Fetch and use only while the sun is at least this high over Nevis.
    min_sun_elevation_deg: float = 12.0


class Goes(BaseModel):
    enabled: bool = True
    # goes: GOES-19 infrared through the rain proxy (Nevis: no radar).
    # mrms: NOAA's radar rain-rate mosaic (US sites); bucket_url and product
    # then name the MRMS bucket and product, and band is unused.
    source: Literal["goes", "mrms"] = "goes"
    bucket_url: str = "https://noaa-goes19.s3.amazonaws.com"
    product: str = "ABI-L2-CMIPF"
    band: int = 13
    domain: Domain
    # Frames are fetched at this cadence (10 = every full-disk scan). Raise to
    # 20 or 30 if bandwidth per frame ever exceeds max_bytes_per_frame.
    cadence_minutes: int = 10
    max_bytes_per_frame: int = 5_000_000
    # How far back to catch up after a restart or outage.
    catchup_minutes: int = 60
    tiles_dir: str = "/data/goes"
    tile_retention_days: float = 14
    visible: Visible = Field(default_factory=Visible)


class ProxyParams(BaseModel):
    version: str = "ae1998-v1"
    a: float = 1.1183e11
    b: float = 3.6382e-2
    c: float = 1.2
    # Tops warmer than this are treated as not raining.
    max_tb_k: float = 253.0
    cap_mm_h: float = 72.0


class Background(BaseModel):
    """Warm trade-wind showers the IR proxy cannot see. The models give the
    hourly chance of a shower; the satellite's low cloud upwind scales it up
    or down; the result is added to the ensemble as random showers. Every
    number here is a starting guess until the Tempest calibrates it."""

    enabled: bool = True
    version: str = "bg-v1"
    # Model runs fetched longer ago than this are not used. 7 h, so AROME
    # (a new run every 6 h) always counts; Open-Meteo runs refresh hourly.
    max_model_age_minutes: float = 420
    # Hourly shower chance when the models say nothing (prior), and how many
    # models' worth of weight it gets.
    prior_hourly: float = 0.04
    prior_weight: float = 1.0
    # A model hour counts as a shower at or above this (deterministic models).
    wet_mm: float = 0.1
    # Shower amount: the wet models' median hourly amount, at least this.
    min_shower_mm: float = 0.5
    # Low-cloud cover upwind: at this fraction the model chance is used as
    # is; less cloud scales it down, more scales it up, within these limits.
    coverage_ref: float = 0.25
    multiplier_min: float = 0.3
    multiplier_max: float = 2.0
    max_hourly: float = 0.9
    # Night: an ocean pixel is low cloud when this much colder than clear sea.
    ir_cloud_delta_k: float = 4.0
    # Day: low cloud when visible reflectance (sun-corrected) is above this.
    vis_cloud_reflectance: float = 0.22
    # Look at low cloud within this radius of where the air will come from.
    radius_km: float = 6.0
    # Steering when no usable low-cloud motion: the trades, FROM this
    # direction at this speed.
    default_from_deg: float = 85.0
    default_speed_kmh: float = 25.0


class Nearcast(BaseModel):
    """Showers already falling on a nearby station, carried to each point
    along the low-cloud motion (or the stations' wind). Lead time is minutes:
    the stations are 1–6 km apart and report every few minutes."""

    enabled: bool = True
    version: str = "near-v1"
    # A station is raining when it gained at least this much in the window.
    min_rain_mm: float = 0.2
    window_minutes: float = 20
    # Readings older than this are ignored (station or HA lag).
    max_report_age_minutes: float = 20
    # A shower hits a point when the point lies within this distance either
    # side of the station's track; the chance falls off linearly to it.
    cross_track_km: float = 3.0
    hit_probability: float = 0.7
    # How long a shower lasts at a point, and the timing spread.
    duration_minutes: float = 20
    timing_spread: float = 0.35
    # Surface wind is slower than the cloud: scale it to steering.
    wind_to_steering: float = 1.4


class Terrain(BaseModel):
    """Windward lift, lee rain shadow and height, applied to the warm-shower
    layers (see nowcast/terrain.py). Starting guesses."""

    enabled: bool = True
    version: str = "oro-v1"
    # f = exp(height_gain · km + uplift_gain · upslope m/s), clipped.
    height_gain_per_km: float = 0.6
    uplift_gain_per_ms: float = 0.8
    # Rain formed over a slope lands this many minutes of wind downwind.
    drift_minutes: float = 6.0
    smooth_km: float = 1.0
    factor_min: float = 0.4
    factor_max: float = 2.5
    # Our own 1 km model's rain pattern (nowcast/wrf_pattern.py), blended with
    # the formula above: weight 1 is the 1 km pattern alone, 0 the formula.
    # The pattern is the mean of the runs of the last `wrf_days`, smoothed;
    # below `wrf_min_mm` per hour there is too little rain to show one, and
    # `wrf_eps_mm` keeps nearly dry squares from swinging the ratio.
    wrf_pattern: bool = True
    wrf_weight: float = 0.5
    wrf_days: float = 3.0
    wrf_smooth_km: float = 1.5
    wrf_min_mm: float = 0.01
    wrf_eps_mm: float = 0.02


class Radar(BaseModel):
    """The synthetic radar: the nowcast's chance of rain on a ~1 km grid
    over Nevis, every 10 min for 3.5 h. Not a radar; a map of the forecast."""

    enabled: bool = True
    domain: Domain = Domain(lat_min=17.08, lat_max=17.23, lon_min=-62.67, lon_max=-62.52, step_deg=0.01)
    # A cell is "raining" in a 10-min step at or above this much rain.
    wet_mm_per_step: float = 0.05


class Imminent(BaseModel):
    """Rain in the next few minutes at the house, re-checked every couple of
    minutes, for phone alerts (binary_sensor.<prefix>_rain_soon). Built from
    the newest radar frame carried along the motion (radar sites), the last
    satellite nowcast (Nevis), showers on the nearby stations carried
    downwind, and the house's own rain sensor."""

    enabled: bool = True
    version: str = "soon-v1"
    every_minutes: int = 2
    window_minutes: int = 10           # "rain within the next N minutes"
    horizon_minutes: int = 30          # how far "minutes until rain" looks
    members: int = 40
    # What counts as rain at the house: a rate at least this.
    rain_rate_mm_h: float = 0.5
    # Radar frame older than this → the radar layer is left out.
    max_radar_age_minutes: float = 10
    # Last satellite nowcast older than this (issue time) → left out.
    max_nowcast_age_minutes: float = 25
    # Position error of the carried rain: this much at the start, growing
    # by `position_growth_km_per_min` with each minute carried.
    position_sigma_km: float = 1.5
    position_growth_km_per_min: float = 0.12
    speed_spread: float = 0.2          # s.d. of speed, fraction of it
    direction_spread_deg: float = 12.0
    # A wet reading from the house's own rain-rate sensor counts as "raining now" while newer than this.
    rain_now_max_age_minutes: float = 15
    # Alert: on at this chance of rain within the window; off again only
    # below (alert − hysteresis) and after it has been on min_on_minutes.
    alert_probability: float = 0.6
    alert_hysteresis: float = 0.2
    min_on_minutes: float = 15
    # Satellite sites: the nowcast's model background (hourly model rain
    # scaled by low cloud) says "showery hour", not "shower in minutes".
    # It counts only when there is evidence of a shower now: a nearby
    # station wet, or the satellite part itself at least this likely.
    # Without it, Nevis rang 31 times in 5 days for 2 rains.
    model_needs_evidence: bool = True
    evidence_probability: float = 0.1
    # Satellite sites with Météo-France's Antilles radar (Nevis): carry its
    # newest frame along its own motion as one more layer. Replaying 1–15 Dec
    # (25 rain starts): 20 warned instead of 12, 16 alerts followed by rain
    # instead of 11, 46 alerts instead of 37.
    mf_radar_layer: bool = True
    # There, while that radar is current, it alone forecasts (the house's own
    # sensor still counts); the other layers are only shown. Replaying the
    # stored checks 15 Dec to 1 Jan 2027: 13 alerts instead of 25 at the
    # cottage gauge, 7 followed by rain either way, 5 of 11 rain starts warned
    # either way; at the house 3 of 5 alerts right instead of 2 of 11. The
    # radar's chance was the only one better than always quoting the average.
    radar_decides: bool = True
    radar_alert_probability: float = 0.5   # alert_probability while it decides


class NowcastParams(BaseModel):
    step_minutes: int = 10
    horizon_minutes: int = 210
    motion_frames: int = 3
    # Newest frame older than this → stale: nothing published as current.
    max_frame_age_minutes: float = 35
    # Gap between consecutive frames above this breaks the sequence.
    max_frame_gap_minutes: float = 15
    min_valid_fraction: float = 0.95
    members: int = 20
    # Average over this radius around a point: absorbs geolocation error and
    # parallax (cloud tops 10 km up appear ~3–4 km from where they are).
    point_radius_km: float = 5.0
    steps_min_wet_fraction: float = 0.02
    # Radar: below this fraction of the domain raining, the tracked motion is
    # noise; it is marked unreliable and not drawn.
    radar_min_motion_wet_fraction: float = 0.003
    wet_rate_mm_h: float = 0.1
    # Advection ensemble: s.d. of the motion perturbation, as a fraction of
    # speed, with a floor (pixels per step).
    motion_perturbation: float = 0.3
    motion_perturbation_floor_px: float = 0.3
    proxy: ProxyParams = ProxyParams()
    background: Background = Field(default_factory=Background)
    nearcast: Nearcast = Field(default_factory=Nearcast)
    radar: Radar = Field(default_factory=Radar)
    terrain: Terrain = Field(default_factory=Terrain)
    imminent: Imminent = Field(default_factory=Imminent)
    # Which nowcast Home Assistant gets: "satellite" (the GOES proxy, or MRMS
    # at Beach, plus the warm-shower layers), or a Météo-France radar variant:
    # "radar" (radar alone) or "hybrid" (radar + warm-shower layers). Where a
    # variant does not run (Beach) or is not current for a run, that run
    # publishes the satellite nowcast instead. "radar" since 2026-12-07: the
    # best calibrated in the weekly report; set "satellite" to go back.
    publish: Literal["satellite", "radar", "hybrid"] = "radar"


class Mos(BaseModel):
    """Phase 2 bias correction (packages/mos). Pass-through until the gate's
    data exists; nothing to set meanwhile."""

    enabled: bool = True
    version_prefix: str = "mos-v1"
    # Until a model trained here is promoted: the one trained on past years
    # (packages/mos/history.json). Chances only, and only at Nevis.
    use_history: bool = True
    # One training case per day, issued at this hour, for the next 24 h.
    issue_hour_utc: int = 12
    # The gate: ~6 months, with enough wet days to learn from.
    min_cases: int = 180
    min_wet_days: int = 30
    # A threshold with fewer cases than this on either side keeps the raw
    # consensus fraction instead of a fitted model.
    min_class_cases: int = 10
    thresholds_mm: list[float] = [0.1, 1.0, 5.0, 10.0]
    holdout_fraction: float = 0.3
    # Wind, humidity and pressure features come from this model.
    primary_model: str = "ecmwf_ifs025"
    models_dir: str = "/data/mos"
    lookback_days: int = 730
    train_day_of_week: str = "sun"
    train_hour: int = 6
    train_minute: int = 50


class Climate(BaseModel):
    """Multi-year rainfall context (packages/climate). Defaults work as is."""

    enabled: bool = True
    # The ERA5 cell holding Nevis's high ground (centre 17.25 N, 62.5 W,
    # model height 763 m). Fixed, not derived from the house: the house sits
    # half-way between this cell and the sea cell to its south.
    latitude: float = 17.25
    longitude: float = -62.5
    source_name: str = "era5_nevis"
    label: str = "ERA5 reanalysis (ECMWF), via Open-Meteo"
    caveat: str = ("ERA5 sees Nevis as one 25 km grid cell, mostly sea, so its totals are lower than the island's "
                   "real rain. Use it for how unusual a period is, not for amounts.")
    base_url: str = "https://archive-api.open-meteo.com/v1/archive"
    model: str = "era5"
    # ERA5 runs ~5–7 days behind. The gap up to yesterday is filled with
    # ECMWF IFS forecasts (same model family), scaled to ERA5 by their ratio
    # over the last year of overlap, marked provisional and replaced by ERA5
    # as it arrives.
    fill_gap: bool = True
    gap_source_name: str = "ifs_provisional"
    gap_url: str = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    gap_model: str = "ecmwf_ifs025"
    gap_overlap_days: int = 365
    start: str = "1991-01-01"
    # WMO normal period.
    baseline_start: int = 1991
    baseline_end: int = 2020
    # ERA5 is revised for a few days after first release: refetch this many.
    refresh_days: int = 21
    oni_url: str = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
    # A line for the scored gauge's own total this year on the year chart,
    # named this (e.g. "Tempest at the house"); none when unset. Days before
    # the raw record come from HA's long-term statistics (`nevis gauge-history`).
    gauge_label: str | None = None
    dry_day_mm: float = 1.0
    history_years: int = 10
    update_hour: int = 6
    update_minute: int = 25


class MfRadarProduct(BaseModel):
    observation: Literal["LAME_D_EAU", "REFLECTIVITE"]
    maille: int
    suffix: Literal[".h5", ".gz"]


class MfRadarSweeps(BaseModel):
    """One radar's individual sweeps (polar, BUFR with Météo-France local
    tables), saved as served. Le Moule (90) scans 6.0/4.4/3.0/1.6/0.8/0.0°;
    which antenna-turn letter is which angle is not documented, so all are
    kept until the BUFR can be decoded."""

    station: int
    observation: Literal["PAG", "PAM"] = "PAG"
    tours: str = "ABCDEF"


class MfRadar(BaseModel):
    """Archive Météo-France's Antilles radar mosaic (Guadeloupe + Martinique
    radars) every frame. Runs only where the site lies inside the mosaic and
    METEOFRANCE_API_KEY is set, so Beach never fetches it."""

    enabled: bool = True
    base_url: str = "https://public-api.meteofrance.fr/public/DPRadar/v1"
    zone: str = "ANTILLES"
    products: list[MfRadarProduct] = [
        MfRadarProduct(observation="LAME_D_EAU", maille=500, suffix=".h5"),
        MfRadarProduct(observation="REFLECTIVITE", maille=1000, suffix=".gz"),
    ]
    # PAG = clutter-corrected reflectivity, its spread and radial velocity,
    # per sweep: ~55 kB each, ~95 MB a day for all six of Le Moule's.
    sweeps: list[MfRadarSweeps] = [MfRadarSweeps(station=90)]
    archive_dir: str = "/data/mfradar"
    # Frames are 5 min apart and only the newest is served: check every
    # minute so a late frame is never skipped.
    check_seconds: int = 60
    timeout_s: float = 30
    # Météo-France refuses some connections and sometimes answers 500: wait
    # this long before each retry. Shared by all requests of one check, so a
    # bad spell costs it at most this many extra requests a minute.
    retry_waits_s: list[float] = [5, 15]
    min_bytes: int = 1000
    # A second nowcast from these frames alone, stored beside the main one
    # as `<point>|radar` and scored as its own row; never published.
    nowcast: bool = True
    # Pixels below this quality index (0–100) are left out.
    min_quality: float = 20


class Mqtt(BaseModel):
    enabled: bool = True
    discovery_prefix: str = "homeassistant"
    base_topic: str = "nevis"
    # Entity IDs are `<domain>.<entity_prefix>_<name>`; defaults to base_topic.
    entity_prefix: str | None = None
    device_name: str = "Nevis forecast"
    # binary_sensor.nevis_rain_imminent is on above this probability of
    # measurable rain in the next hour.
    imminent_probability: float = 0.5


class Settings(BaseModel):
    site: Site
    home_assistant: HomeAssistant
    open_meteo: OpenMeteo
    pairing: dict[str, str]
    verification: Verification
    catchment: Catchment = Field(default_factory=Catchment)
    gaps: Gaps
    quality: Quality = Field(default_factory=Quality)
    storage: Storage
    web: Web = Web()
    arome: Arome | None = None
    stations: list[Station] = []
    climate: Climate = Field(default_factory=Climate)
    mos: Mos = Field(default_factory=Mos)

    def forecast_models(self) -> list[str]:
        """Every model logged and scored, in a fixed order (colours follow)."""
        out = list(self.open_meteo.models)
        if self.arome is not None and self.arome.enabled:
            out.append(self.arome.model)
        return out

    def scoring_point(self) -> str:
        """Where verification observes rain: the station carrying the paired
        rain key, else the house."""
        key = self.pairing.get("precipitation")
        for st in self.stations:
            if st.rain_key and st.rain_key == key:
                return st.name
        return "house"
    goes: Goes | None = None
    nowcast: NowcastParams = NowcastParams()
    mqtt: Mqtt = Mqtt()
    mf_radar: MfRadar = Field(default_factory=MfRadar)


class Secrets(BaseSettings):
    """Values that must never be in source, the image, or settings.yaml."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ha_url: str | None = None
    ha_token: SecretStr | None = None
    nevis_dsn: SecretStr | None = None
    mqtt_host: str | None = None
    mqtt_port: int = 1883
    mqtt_username: str | None = None
    mqtt_password: SecretStr | None = None
    # Read-only database login for the web container (created by the
    # service on start when the password is set).
    nevis_web_db_user: str = "nevis_web"
    nevis_web_db_password: SecretStr | None = None
    # Météo-France "Données Radar" API key (portail-api.meteofrance.fr).
    meteofrance_api_key: SecretStr | None = None

    def require_ha(self) -> tuple[str, str]:
        if not self.ha_url or not self.ha_token or not self.ha_token.get_secret_value():
            raise RuntimeError("HA_URL and HA_TOKEN must be set (see .env.example)")
        return self.ha_url.rstrip("/"), self.ha_token.get_secret_value()

    def require_dsn(self) -> str:
        if not self.nevis_dsn:
            raise RuntimeError("NEVIS_DSN must be set (see .env.example)")
        return self.nevis_dsn.get_secret_value()


def default_config_path() -> Path:
    env = os.environ.get("NEVIS_CONFIG")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "config" / "settings.yaml"


def defaults_path() -> Path | None:
    """The settings.yaml that shipped with this image or checkout. On Unraid
    the live one is a host file mounted over /app/config, which hides the
    image's copy, so the image keeps a second copy elsewhere."""
    env = os.environ.get("NEVIS_DEFAULT_CONFIG")
    p = Path(env) if env else Path(__file__).resolve().parents[2] / "config" / "settings.yaml"
    return p if p.is_file() else None


def missing_sections(path: str | Path | None = None, reference: str | Path | None = None) -> list[str]:
    """Top-level sections the shipped settings.yaml has and the live one
    lacks: the sign of a host copy left behind by an image upgrade, which
    silently switches new features off."""
    live = Path(path) if path else default_config_path()
    ref = Path(reference) if reference else defaults_path()
    if ref is None or not live.is_file() or live.resolve() == ref.resolve():
        return []
    with live.open(encoding="utf-8") as a, ref.open(encoding="utf-8") as b:
        live_raw, ref_raw = yaml.safe_load(a) or {}, yaml.safe_load(b) or {}
    # A different site (Beach against the image's Nevis defaults) leaves
    # sections out on purpose: only compare a site with its own defaults.
    src = lambda raw: ((raw.get("home_assistant") or {}).get("source_name"))
    if src(live_raw) != src(ref_raw):
        return []
    have = set(live_raw.keys())
    return [k for k in ref_raw.keys() if k not in have]


def load_settings(path: str | Path | None = None) -> Settings:
    p = Path(path) if path else default_config_path()
    with p.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    # The exact house position is a secret (plan §10): it comes from the
    # environment, and settings.yaml holds only the public island centre.
    for env, field in (("NEVIS_LATITUDE", "latitude"), ("NEVIS_LONGITUDE", "longitude")):
        if os.environ.get(env):
            raw["site"][field] = float(os.environ[env])
    settings = Settings.model_validate(raw)
    # Pairing must point at configured entities, or verification silently
    # scores nothing.
    keys = {e.key for e in settings.home_assistant.entities}
    missing = sorted(set(settings.pairing.values()) - keys)
    if missing:
        raise ValueError(f"pairing refers to unknown entity keys: {missing}")
    if settings.web.observed_rain_key and settings.web.observed_rain_key not in keys:
        raise ValueError(f"web.observed_rain_key refers to an unknown entity key: {settings.web.observed_rain_key}")
    names = [st.name for st in settings.stations]
    if len(set(names)) != len(names) or "house" in names:
        raise ValueError("station names must be unique and not 'house'")
    bad = sorted(st.rain_key for st in settings.stations if st.rain_key and st.rain_key not in keys)
    if bad:
        raise ValueError(f"stations refer to unknown rain keys: {bad}")
    bad = sorted(k for st in settings.stations for k in st.alive_keys if k not in keys)
    if bad:
        raise ValueError(f"stations refer to unknown alive keys: {bad}")
    return settings
