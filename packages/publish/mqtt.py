"""Home Assistant entities over MQTT discovery.

Availability is layered, because a silently stale rain forecast is worse
than none (plan §8):

  nevis/status                 last-will: "offline" the moment the service or
                               the link to the broker dies
  nevis/nowcast/availability   "offline" whenever the nowcast is stale or
                               could not run
  nevis/catch/availability     "offline" until a catchment ratio exists
  nevis/skill/availability     "offline" until the 1 h nowcast has enough
                               scored hours for a skill score
  nevis/soon/availability      "offline" while the rain-in-the-next-few-
                               minutes check has nothing current to go on

The rain-soon entities have their own state topic (nevis/soon/state),
re-published every couple of minutes, and expire in HA if it stops.

Every entity also refers to nevis/status, so a dead service takes them all
`unavailable` within ~45 s (keepalive 30 s). nowcast_age is re-published
every 60 s by its own timer (`tick`), measured from the GOES frame time, so
a hung pipeline shows its age climbing.

Each entity lists the layers that apply to it with availability_mode "all",
so Figtree shows `unavailable` rather than an old number.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime

from nevis_forecast.config import Secrets, Settings
from nevis_forecast.nowcast.engine import NowcastResult
from nevis_forecast.timeutil import utcnow

log = logging.getLogger(__name__)

MM_PER_IN = 25.4


@dataclass(frozen=True)
class Entity:
    component: str      # sensor | binary_sensor
    object_id: str      # → sensor.nevis_<object_id>
    name: str
    field: str          # key in the state JSON
    layers: tuple[str, ...]
    unit: str | None = None
    device_class: str | None = None
    state_class: str | None = None
    icon: str | None = None
    diagnostic: bool = False
    # Decimals HA shows (in the native unit; HA adds digits when it converts,
    # e.g. mm → in).
    precision: int | None = None
    # State topic under the base: "state" for the 10-minute nowcast, "soon"
    # for the every-couple-of-minutes rain-soon check.
    topic: str = "state"


ENTITIES = (
    Entity("sensor", "rain_prob_1h", "Rain probability next 1 h", "rain_prob_1h", ("nowcast",), "%", None, "measurement", "mdi:weather-rainy", precision=0),
    Entity("sensor", "rain_prob_2h", "Rain probability next 2 h", "rain_prob_2h", ("nowcast",), "%", None, "measurement", "mdi:weather-rainy", precision=0),
    Entity("sensor", "rain_prob_3h", "Rain probability next 3 h", "rain_prob_3h", ("nowcast",), "%", None, "measurement", "mdi:weather-rainy", precision=0),
    # No "precipitation" device class on the rain entities: with it, HA
    # converts the state to the unit system (inches at Figtree), and the
    # contract is that these states are millimetres.
    Entity("sensor", "expected_rain_3h", "Expected rain next 3 h", "expected_rain_3h", ("nowcast",), "mm", None, "measurement", "mdi:weather-pouring", precision=1),
    Entity("sensor", "expected_catch_3h", "Expected cistern catch next 3 h", "expected_catch_3h", ("nowcast", "catch"), "gal", None, "measurement", "mdi:water-plus", precision=0),
    Entity("binary_sensor", "rain_imminent", "Rain imminent", "rain_imminent", ("nowcast",), None, "moisture"),
    # Rain within the next 10 minutes: the one for phone alerts.
    Entity("binary_sensor", "rain_soon", "Rain in the next 10 min", "rain_soon", ("soon",), None, "moisture",
           icon="mdi:umbrella-alert", topic="soon"),
    Entity("sensor", "rain_prob_10min", "Rain probability next 10 min", "rain_prob_10min", ("soon",), "%", None,
           "measurement", "mdi:weather-rainy", precision=0, topic="soon"),
    Entity("sensor", "minutes_until_rain", "Minutes until rain", "minutes_until_rain", ("soon",), "min", None,
           "measurement", "mdi:timer-outline", precision=0, topic="soon"),
    Entity("sensor", "forecast_rain_24h", "Forecast rain next 24 h", "forecast_rain_24h", ("models",), "mm", None, "measurement", "mdi:weather-pouring", precision=1),
    # Local calendar days, the same model median as the site's day cards.
    Entity("sensor", "rain_today", "Forecast rain rest of today", "rain_today", ("days",), "mm", None, "measurement", "mdi:calendar-today", precision=1),
    Entity("sensor", "rain_tomorrow", "Forecast rain tomorrow", "rain_tomorrow", ("days",), "mm", None, "measurement", "mdi:calendar-arrow-right", precision=1),
    Entity("sensor", "nowcast_age", "Nowcast age", "nowcast_age", (), "min", "duration", "measurement", "mdi:timer-sand", True, precision=0),
    Entity("sensor", "catchment_ratio", "Catchment ratio", "catchment_ratio", ("catch",), "gal/in", None, "measurement", "mdi:home-roof", True, precision=0),
    # running | stale | error | starting. Only the last will takes it away.
    Entity("sensor", "nowcast_status", "Nowcast status", "nowcast_status", (), icon="mdi:satellite-variant", diagnostic=True),
    Entity("sensor", "forecast_24h_mode", "Forecast 24 h mode", "forecast_24h_mode", ("models",), icon="mdi:tune-variant", diagnostic=True),
    Entity("sensor", "nowcast_skill", "Nowcast skill 1 h vs persistence", "nowcast_skill", ("skill",), "%", None, "measurement", "mdi:bullseye-arrow", True, precision=0),
)

# Plausible catchment ratios. Outside this the cistern page treats the value
# as a fault, so it is never published (the entity goes unavailable).
CATCH_RANGE = (200.0, 6000.0)


def with_all_fields(st: dict, topic: str) -> dict:
    """Every field a discovery template on `topic` reads, null where there is
    no value. A missing key makes HA log a template warning on every message;
    null reads as unknown, and the availability topics still apply."""
    return {**{e.field: None for e in ENTITIES if e.topic == topic}, **st}


def nowcast_source(res: NowcastResult | None, settings: Settings) -> str:
    """What the published nowcast is made from, for the `source` attribute."""
    ly = (res.layers if res is not None else None) or {}
    pub = ly.get("published")
    if pub == "radar":
        return "Météo-France Antilles radar (measured rain), moved forward; no warm-shower layers"
    if pub == "hybrid":
        return ("Météo-France Antilles radar (measured rain), moved forward, + model background for warm "
                "trade-wind showers + showers on nearby stations carried downwind")
    if settings.goes is not None and settings.goes.source == "mrms":
        return "NOAA MRMS radar rain rate (measured rain), moved forward"
    s = ("GOES-19 IR cloud-top PROXY (not a measurement) + model background for warm trade-wind "
         "showers scaled by low cloud upwind + showers on nearby stations carried downwind")
    if pub == "satellite" and ly.get("published_note"):
        s += f" ({ly['published_note']})"
    return s


def daily_rain(vals, now: datetime, tz: str, n_days: int = 5) -> list[dict]:
    """Per-local-day model rain from hourly rows (run_id, valid_time, value):
    the median, lowest and highest model total for the rest of today and the
    next days. A run missing any hour of a day gets no total for it, as on
    the site's day cards."""
    import pandas as pd

    now_ts = pd.Timestamp(now)
    v = vals[vals["valid_time"] > now_ts].copy()
    if v.empty:
        return []
    v["day"] = pd.DatetimeIndex(v["valid_time"]).tz_convert(tz).date
    today = now_ts.tz_convert(tz).date()
    out = []
    for day, g in v.groupby("day"):
        # Hourly valid times of that local day still to come (00:00..23:00,
        # grouped by date as the site does).
        first = max(pd.Timestamp(day).tz_localize(tz), now_ts.floor("h") + pd.Timedelta(hours=1))
        last = (pd.Timestamp(day) + pd.Timedelta(hours=23)).tz_localize(tz)
        need = int((last - first) / pd.Timedelta(hours=1)) + 1
        tot = g.groupby("run_id")["value"].agg(lambda x: x.sum() if x.notna().sum() >= need else float("nan")).dropna()
        if not len(tot):
            continue
        out.append({"date": str(day), "rest_of_day": day == today, "median_mm": round(float(tot.median()), 1),
                    "min_mm": round(float(tot.min()), 1), "max_mm": round(float(tot.max()), 1), "models": int(len(tot))})
    return out[:n_days]


def build_state(res: NowcastResult | None, settings: Settings, catch_gal_per_in: float | None,
                forecast_24h: dict | None, now: datetime | None = None, skill: dict | None = None,
                days: list[dict] | None = None) -> dict:
    """The JSON published on nevis/state, plus which layers are online."""
    now = now or utcnow()
    if catch_gal_per_in is not None and not (CATCH_RANGE[0] <= catch_gal_per_in <= CATCH_RANGE[1]):
        log.warning("catchment ratio %.0f gal/in outside %s: not published", catch_gal_per_in, CATCH_RANGE)
        catch_gal_per_in = None
    thr = settings.verification.rain_threshold_mm
    st: dict = {"updated_at": now.isoformat()}
    nowcast_ok = res is not None and res.current
    if res is not None and res.frame_time is not None:
        st["nowcast_age"] = round((now - res.frame_time).total_seconds() / 60)
    else:
        st["nowcast_age"] = None
    st["nowcast_status"] = ("starting" if res is None else "running" if res.status in ("ok", "dry")
                            else "stale" if res.status == "stale" else "error")
    if nowcast_ok:
        w = {h: res.window("house", now, h, thr) for h in (1, 2, 3)}
        if any(v is None for v in w.values()):
            nowcast_ok = False
        else:
            from nevis_forecast.verify.calibrate import apply as calibrated

            for h in (1, 2, 3):
                st[f"rain_prob_{h}h"] = round(100 * calibrated(w[h]["prob"], res.calibration.get(h)))
            st["expected_rain_3h"] = round(w[3]["mean_mm"], 1)
            st["expected_rain_3h_p10"] = round(w[3]["p10_mm"], 1)
            st["expected_rain_3h_p90"] = round(w[3]["p90_mm"], 1)
            st["rain_imminent"] = ("ON" if calibrated(w[1]["prob"], res.calibration.get(1)) >= settings.mqtt.imminent_probability
                                   else "OFF")
            if catch_gal_per_in is not None:
                st["expected_catch_3h"] = round(w[3]["mean_mm"] / MM_PER_IN * catch_gal_per_in)
    if catch_gal_per_in is not None:
        st["catchment_ratio"] = round(catch_gal_per_in)
    if forecast_24h is not None:
        st["forecast_rain_24h"] = round(forecast_24h["median_mm"], 1)
        # No bias correction exists yet (Phase 2): the 24 h figure is the raw
        # model consensus.
        st["forecast_24h_mode"] = forecast_24h.get("mode", "pass_through")
    days_ok = False
    if days:
        from datetime import timedelta
        from zoneinfo import ZoneInfo

        today = now.astimezone(ZoneInfo(settings.site.timezone)).date()
        by = {d["date"]: d for d in days}
        t, tm = by.get(str(today)), by.get(str(today + timedelta(days=1)))
        # Late in the evening there may be no hour of today left to forecast.
        st["rain_today"] = t["median_mm"] if t else None
        st["rain_tomorrow"] = tm["median_mm"] if tm else None
        days_ok = tm is not None
    if skill is not None:
        st["nowcast_skill"] = round(100 * skill["bss"])
    attrs = {
        "status": res.status if res else "none",
        "method": res.method if res else None,
        "frame_time": res.frame_time.isoformat() if res and res.frame_time else None,
        "detail": res.detail if res else "no nowcast yet",
        "source": nowcast_source(res, settings),
        "proxy_version": res.proxy_version if res else None,
        "skill": "unverified until the weekly report shows it beating persistence and climatology",
        "calibration": ("adopted for " + ", ".join(f"{h} h" for h in sorted(res.calibration))
                        if res is not None and res.calibration else "off: waiting for verification data at the house gauge"),
        "catchment": ("ESTIMATE" if catch_gal_per_in is not None else
                      f"not available: needs {settings.catchment.min_valid_events} storms of at least "
                      f"{settings.catchment.min_event_rain_in} in at the house while the cistern has room (not overflowing)")
                     if settings.catchment.enabled else "no cistern at this site",
        "forecast_rain_24h": ((f"bias-corrected (MOS {forecast_24h['version']}); raw median {forecast_24h.get('raw_median_mm')} mm"
                               if forecast_24h and forecast_24h.get("mode") == "corrected"
                               else "raw multi-model median, NOT corrected (Phase 2 MOS still learning)"
                               + ("; chance_24h is corrected" if (forecast_24h or {}).get("probs") else ""))),
        "chance_24h": (forecast_24h or {}).get("probs"),
        # Raw model output by local day (median and the models' range), for
        # dashboards; uncorrected, like the site's day cards.
        "daily_rain": days or [],
        "nowcast_skill": (f"Brier skill vs persistence, 1 h, last {skill['days']} days: {skill['n']} hours "
                          f"({skill['n_wet']} rainy) at {skill['gauge']}") if skill else
                         "not enough scored hours yet",
    }
    if nowcast_ok and res is not None:
        sat1 = res.window("house", now, 1, thr, satellite_only=True) if res.sat_points else None
        attrs["rain_prob_1h_satellite_only"] = None if sat1 is None else round(100 * sat1["prob"])
        ly = res.layers or {}
        bgh = ((ly.get("background") or {}).get("points") or {}).get("house") or []
        attrs["warm_shower_chance_this_hour"] = round(100 * bgh[0]["chance"]) if bgh else None
        arr = [a for a in ((ly.get("nearcast") or {}).get("arrivals") or []) if a.get("point") == "house"]
        attrs["shower_arriving"] = (
            f"{arr[0]['station']}: ~{max(arr[0]['minutes_from_now'], 0)} min, {round(100 * arr[0]['chance'])}% chance"
            if arr else None)
        steer = ly.get("steering")
        attrs["steering"] = (f"from {steer['from_deg']}° at {steer['speed_kmh']} km/h ({steer['source']})"
                             if steer else None)
    layers = {"nowcast": nowcast_ok, "catch": catch_gal_per_in is not None, "models": forecast_24h is not None,
              "skill": skill is not None, "days": days_ok}
    return {"state": with_all_fields(st, "state"), "attributes": attrs, "layers": layers}


def soon_skill(rec: dict | None) -> str:
    """The alert's track record in words, as the page gives it."""
    if not rec or not rec.get("alerts") and not rec.get("rain_starts"):
        return "unverified: not enough alert history yet"
    a, hit = rec.get("alerts") or 0, rec.get("alerts_followed_by_rain") or 0
    n, w = rec.get("rain_starts") or 0, rec.get("rain_starts_warned") or 0
    lead = rec.get("median_lead_min")
    return (f"last {rec.get('days', 30)} days: {hit} of {a} alerts followed by rain; "
            f"{w} of {n} rain starts warned" + (f", typically {round(lead)} min ahead" if lead is not None else ""))


def soon_state(r, now: datetime | None = None) -> dict:
    """State, attributes and availability for the rain-soon entities.
    minutes_until_rain is null (HA: unknown) when rain within the horizon is
    not more likely than not: there is no time to give, not a zero."""
    now = now or utcnow()
    ok = r is not None and r.available
    st = {"updated_at": now.isoformat()}
    if ok:
        st["rain_soon"] = "ON" if r.alert else "OFF"
        st["rain_prob_10min"] = round(100 * r.prob)
        st["minutes_until_rain"] = None if r.minutes_until is None else round(r.minutes_until)
    ly = (r.layers if r is not None else None) or {}
    attrs = {
        "status": r.status if r is not None else "starting",
        "reason": r.reason if r is not None else "",
        "raining_now": r.raining_now if r is not None else None,
        "window_minutes": r.window_minutes if r is not None else None,
        "checked_at": r.issued_at.isoformat() if r is not None else None,
        "detail": r.detail if r is not None else "",
        "sources": {k: v.get("status", "ok") if isinstance(v, dict) and "status" in v else "ok" for k, v in ly.items()},
        "chance_by_source": {k: round(100 * v["prob"]) for k, v in ly.items() if isinstance(v, dict) and v.get("prob") is not None},
        "motion": (ly.get("radar") or {}).get("motion") or (ly.get("stations") or {}).get("steering"),
        "skill": soon_skill(getattr(r, "record", None) if r is not None else None),
    }
    return {"state": with_all_fields(st, "soon"), "attributes": attrs, "layers": {"soon": ok}}


def discovery_payloads(settings: Settings) -> dict[str, dict]:
    base = settings.mqtt.base_topic
    pre = settings.mqtt.discovery_prefix
    prefix = settings.mqtt.entity_prefix or base
    device = {"identifiers": [f"{prefix}_forecast"], "name": settings.mqtt.device_name, "manufacturer": "nevis-forecast",
              "model": "nowcast + model log", "sw_version": "phase1"}
    out = {}
    nowcast_on = settings.goes is not None and settings.goes.enabled
    for e in ENTITIES:
        if "catch" in e.layers and not settings.catchment.enabled:
            continue                      # no cistern at this site
        if not nowcast_on and ("nowcast" in e.layers or "soon" in e.layers or e.object_id.startswith("nowcast_")):
            continue                      # no nowcast at this site
        if "soon" in e.layers and not settings.nowcast.imminent.enabled:
            continue
        avail = [{"topic": f"{base}/status"}] + [{"topic": f"{base}/{layer}/availability"} for layer in e.layers]
        cfg = {
            # default_entity_id replaced object_id in HA 2025.10 (Figtree runs 2026.11).
            "name": e.name, "unique_id": f"{prefix}_{e.object_id}",
            "default_entity_id": f"{e.component}.{prefix}_{e.object_id}",
            "state_topic": f"{base}/state" if e.topic == "state" else f"{base}/{e.topic}/state",
            "value_template": "{{ value_json.%s }}" % e.field,
            "json_attributes_topic": f"{base}/attributes" if e.topic == "state" else f"{base}/{e.topic}/attributes",
            "availability": avail, "availability_mode": "all", "device": device,
        }
        for k, v in (("unit_of_measurement", e.unit), ("device_class", e.device_class),
                     ("state_class", e.state_class), ("icon", e.icon)):
            if v:
                cfg[k] = v
        if e.precision is not None:
            cfg["suggested_display_precision"] = e.precision
        if e.topic == "soon":
            # Re-published every couple of minutes; if that stops, HA shows
            # unavailable rather than an old "no rain coming".
            cfg["expire_after"] = max(600, settings.nowcast.imminent.every_minutes * 60 * 4)
        if e.diagnostic:
            cfg["entity_category"] = "diagnostic"
        if e.component == "binary_sensor":
            cfg["payload_on"], cfg["payload_off"] = "ON", "OFF"
        out[f"{pre}/{e.component}/{prefix}/{e.object_id}/config"] = cfg
    return out


class MqttPublisher:
    """Thin wrapper over paho. Connects in the background and reconnects on
    its own; publishing while disconnected is logged, never raised."""

    def __init__(self, settings: Settings, secrets: Secrets, extras=None, client=None):
        self.s = settings
        self.base = settings.mqtt.base_topic
        self.extras = extras or (lambda: (None, None, None))
        if client is None:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="nevis-forecast")
            if secrets.mqtt_username:
                client.username_pw_set(secrets.mqtt_username,
                                       secrets.mqtt_password.get_secret_value() if secrets.mqtt_password else None)
            client.will_set(f"{self.base}/status", "offline", qos=1, retain=True)
            client.on_connect = self._on_connect
            client.reconnect_delay_set(1, 120)
            # 30 s keepalive: the broker sends the last will within ~45 s of
            # the service dying.
            client.connect_async(secrets.mqtt_host, secrets.mqtt_port, keepalive=30)
            client.loop_start()
        self.c = client
        self._last_payload: dict | None = None
        self._last_soon: dict | None = None
        self._frame_time = None

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if getattr(reason_code, "is_failure", False):
            log.error("MQTT connect refused: %s", reason_code)
            return
        log.info("MQTT connected")
        self.announce()
        if self._last_payload is not None:
            self._send(self._last_payload)
        if getattr(self, "_last_soon", None) is not None:
            self._send(self._last_soon, "soon")

    def announce(self) -> None:
        for topic, cfg in discovery_payloads(self.s).items():
            self.c.publish(topic, json.dumps(cfg), qos=1, retain=True)
        self.c.publish(f"{self.base}/status", "online", qos=1, retain=True)

    def publish_nowcast(self, res: NowcastResult | None) -> dict:
        """Publish the state; `res` is None at a site without a nowcast."""
        ex = self.extras()
        catch, fc24 = ex[0], ex[1]
        skill = ex[2] if len(ex) > 2 else None
        days = ex[3] if len(ex) > 3 else None
        payload = build_state(res, self.s, catch, fc24, skill=skill, days=days)
        self._frame_time = res.frame_time if res is not None else None
        self._last_payload = payload
        self._send(payload)
        return payload

    def publish_soon(self, r) -> dict:
        payload = soon_state(r)
        self._last_soon = payload
        self._send(payload, "soon")
        return payload

    def tick(self, now: datetime | None = None) -> None:
        """Every 60 s, independent of the nowcast loop: re-publish the age of
        the newest frame behind the nowcast. If the loop is stuck the age
        keeps climbing, and past the stale limit the nowcast entities go
        unavailable too."""
        if self._last_payload is None or getattr(self, "_frame_time", None) is None:
            return
        now = now or utcnow()
        age = (now - self._frame_time).total_seconds() / 60
        p = {"state": dict(self._last_payload["state"]), "attributes": self._last_payload["attributes"],
             "layers": dict(self._last_payload["layers"])}
        p["state"]["nowcast_age"] = round(age)
        p["state"]["updated_at"] = now.isoformat()
        if age > self.s.nowcast.max_frame_age_minutes:
            p["layers"]["nowcast"] = False
            p["state"]["nowcast_status"] = "stale"
        self._last_payload = p
        self._send(p)

    def _send(self, payload: dict, topic: str = "state") -> None:
        for layer, ok in payload["layers"].items():
            self.c.publish(f"{self.base}/{layer}/availability", "online" if ok else "offline", qos=1, retain=True)
        pre = self.base if topic == "state" else f"{self.base}/{topic}"
        self.c.publish(f"{pre}/attributes", json.dumps(payload["attributes"]), qos=1, retain=True)
        self.c.publish(f"{pre}/state", json.dumps(payload["state"]), qos=1, retain=True)

    def close(self) -> None:
        try:
            self.c.publish(f"{self.base}/status", "offline", qos=1, retain=True).wait_for_publish(2)
        except Exception:
            pass
        self.c.loop_stop()
        self.c.disconnect()


def extras_from_db(settings: Settings, db):
    """Catchment ratio, the raw 24 h multi-model median, the 1 h nowcast
    skill (recomputed at most hourly) and rain by local day, for publishing."""
    import time

    import numpy as np

    cache = {"skill": None, "at": -1e9}

    def get():
        catch = None
        try:
            c = db.latest_catchment()
            if c and c.get("rolling_median_gal_per_in") is not None:
                catch = float(c["rolling_median_gal_per_in"])
        except Exception as e:
            log.warning("catchment lookup failed: %s", e)
        fc = None
        days = None
        try:
            now = utcnow()
            runs = [r for r in db.latest_runs(settings.forecast_models())
                    if (now - r["fetched_at"]).total_seconds() < settings.web.model_max_age_minutes * 60]
            if runs:
                vals = db.run_values([r["run_id"] for r in runs], ["precipitation"])
                try:
                    days = daily_rain(vals, now, settings.site.timezone)
                except Exception as e:
                    log.warning("daily rain failed: %s", e)
                vals = vals[(vals["valid_time"] > now) & (vals["valid_time"] <= now + np.timedelta64(24, "h"))]
                # Only runs covering all 24 hours: a partial sum reads as drier.
                totals = vals.groupby("run_id")["value"].sum(min_count=24).dropna()
                if len(totals):
                    fc = {"median_mm": float(totals.median()), "models": int(len(totals)), "mode": "pass_through"}
        except Exception as e:
            log.warning("24 h forecast lookup failed: %s", e)
        try:
            from nevis_forecast.mos.model import forecast_now

            corr = forecast_now(settings, db)
            if corr is not None and not corr["amount_corrected"]:
                if fc is not None:                       # chances corrected, the amount still the raw median
                    fc["probs"] = corr["probs"]
            elif corr is not None:
                fc = {"median_mm": corr["amount_mm"], "models": (fc or {}).get("models"), "mode": "corrected",
                      "version": corr["version"], "probs": corr["probs"], "raw_median_mm": corr["raw_median_mm"]}
        except Exception as e:
            log.warning("MOS correction failed, publishing the raw median: %s", e)
        if time.monotonic() - cache["at"] > 3600:
            try:
                from nevis_forecast.verify.skill import nowcast_skill_1h

                cache["skill"] = nowcast_skill_1h(settings, db, utcnow())
            except Exception as e:
                log.warning("nowcast skill failed: %s", e)
                cache["skill"] = None
            cache["at"] = time.monotonic()
        return catch, fc, cache["skill"], days

    return get
