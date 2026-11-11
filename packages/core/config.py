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
    kind: Literal["instant", "daily_total", "event"]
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


class Window(BaseModel):
    name: str
    start_h: int = Field(ge=0)
    length_h: int = Field(gt=0)


class Verification(BaseModel):
    rain_threshold_mm: float = 0.2
    windows: list[Window]
    climatology_prior_strength: float = 5
    reports_dir: str = "/data/reports"


class Catchment(BaseModel):
    event_dry_gap_hours: float = 3
    inflow_lag_hours: float = 2
    min_event_rain_in: float = 0.10
    rolling_events: int = 10
    min_events_for_regression: int = 5
    usable_capacity_gal: float
    overflow_fraction: float = 0.98
    dashboard_guess_gal_per_inch: float | None = None


class Gaps(BaseModel):
    max_missing_fraction: float = 0.01
    default_days: int = 14


class Storage(BaseModel):
    data_path: str = "/data"
    min_free_gb: float = 5
    warn_free_gb: float = 20


class Web(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    # /health fails when the newest forecast fetch is older than this.
    forecast_max_age_minutes: float = 120
    # /health fails when live HA ingest has not confirmed data for this long.
    ingest_max_age_minutes: float = 10
    # Scores on the page cover this many days, recomputed at most this often.
    score_days: int = 30
    score_cache_minutes: float = 30


class Settings(BaseModel):
    site: Site
    home_assistant: HomeAssistant
    open_meteo: OpenMeteo
    pairing: dict[str, str]
    verification: Verification
    catchment: Catchment
    gaps: Gaps
    storage: Storage
    web: Web = Web()


class Secrets(BaseSettings):
    """Values that must never be in source, the image, or settings.yaml."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ha_url: str | None = None
    ha_token: SecretStr | None = None
    nevis_dsn: SecretStr | None = None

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
    return settings
