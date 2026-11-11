"""Log Open-Meteo forecasts, one model per request, exactly as issued.

Home Assistant's Open-Meteo integration offers no model choice and only a
blend, so this calls the API directly.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx

from nevis_forecast.config import OpenMeteo, Site
from nevis_forecast.timeutil import utcnow

log = logging.getLogger(__name__)

PROVIDER = "open-meteo"


@dataclass
class FetchedRun:
    run: dict
    values: list[tuple[str, datetime, float | None]]


def request_params(cfg: OpenMeteo, site: Site, model: str) -> dict:
    return {
        "latitude": site.latitude,
        "longitude": site.longitude,
        "hourly": ",".join(cfg.hourly),
        "models": model,
        "forecast_days": cfg.forecast_days,
        "timezone": "GMT",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "temperature_unit": "celsius",
    }


def parse_response(payload: dict, model: str) -> list[tuple[str, datetime, float | None]]:
    """Long-format (variable, valid_time, value). Hourly precipitation in
    Open-Meteo is the sum over the preceding hour, so valid_time is the END of
    the accumulation period — matching obs_hourly.hour_end.

    Variable keys come back bare for a single-model request, or suffixed with
    `_<model>` in some API versions; both are accepted.
    """
    if "error" in payload and payload.get("error"):
        raise ValueError(f"Open-Meteo error for {model}: {payload.get('reason')}")
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError(f"Open-Meteo response for {model} has no hourly block")
    times = [datetime.fromtimestamp(t, UTC) for t in hourly["time"]]
    suffix = f"_{model}"
    out = []
    for key, series in hourly.items():
        if key == "time":
            continue
        var = key[: -len(suffix)] if key.endswith(suffix) else key
        if len(series) != len(times):
            raise ValueError(f"{model}/{var}: {len(series)} values for {len(times)} times")
        for t, v in zip(times, series):
            out.append((var, t, None if v is None else float(v)))
    return out


def fetch_model_init_time(client: httpx.Client, cfg: OpenMeteo, model: str) -> datetime | None:
    d = cfg.metadata_dirs.get(model)
    if not d:
        return None
    url = cfg.base_url.split("/v1/")[0] + f"/data/{d}/static/meta.json"
    try:
        r = client.get(url, timeout=10)
        r.raise_for_status()
        t = r.json().get("last_run_initialisation_time")
        return datetime.fromtimestamp(int(t), UTC) if t else None
    except Exception as e:  # metadata is a nice-to-have; never block the fetch
        log.info("no init time for %s from %s: %s", model, url, e)
        return None


def fetch_one(client: httpx.Client, cfg: OpenMeteo, site: Site, model: str,
              fetched_at: datetime | None = None) -> FetchedRun:
    fetched_at = fetched_at or utcnow()
    r = client.get(cfg.base_url, params=request_params(cfg, site, model), timeout=30)
    if r.status_code >= 400:
        reason = ""
        try:
            reason = r.json().get("reason", "")
        except Exception:
            reason = r.text[:200]
        raise ValueError(f"Open-Meteo HTTP {r.status_code} for {model}: {reason}")
    body = r.content
    payload = json.loads(body)
    values = parse_response(payload, model)
    run = {
        "provider": PROVIDER,
        "model": model,
        "latitude": site.latitude,
        "longitude": site.longitude,
        "fetched_at": fetched_at,
        "model_init_time": fetch_model_init_time(client, cfg, model),
        "grid_latitude": payload.get("latitude"),
        "grid_longitude": payload.get("longitude"),
        "grid_elevation": payload.get("elevation"),
        "response_sha256": hashlib.sha256(body).hexdigest(),
        "raw_gz": gzip.compress(body) if cfg.store_raw_response else None,
    }
    return FetchedRun(run=run, values=values)


def fetch_all(client: httpx.Client, cfg: OpenMeteo, site: Site) -> tuple[list[FetchedRun], dict[str, str]]:
    """Fetch every configured model. One model failing does not stop the
    others; failures are returned so they are reported, not swallowed."""
    fetched_at = utcnow().replace(microsecond=0)
    runs, failures = [], {}
    for model in cfg.models:
        try:
            runs.append(fetch_one(client, cfg, site, model, fetched_at))
        except Exception as e:
            log.error("Open-Meteo %s failed: %s", model, e)
            failures[model] = str(e)
    return runs, failures
