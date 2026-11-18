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
    Entity("sensor", "forecast_rain_24h", "Forecast rain next 24 h", "forecast_rain_24h", ("models",), "mm", None, "measurement", "mdi:weather-pouring", precision=1),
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


def build_state(res: NowcastResult | None, settings: Settings, catch_gal_per_in: float | None,
                forecast_24h: dict | None, now: datetime | None = None, skill: dict | None = None) -> dict:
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
    if skill is not None:
        st["nowcast_skill"] = round(100 * skill["bss"])
    attrs = {
        "status": res.status if res else "none",
        "method": res.method if res else None,
        "frame_time": res.frame_time.isoformat() if res and res.frame_time else None,
        "detail": res.detail if res else "no nowcast yet",
        "source": ("GOES-19 IR cloud-top PROXY (not a measurement) + model background for warm trade-wind "
                   "showers scaled by low cloud upwind + showers on nearby stations carried downwind"),
        "proxy_version": res.proxy_version if res else None,
        "skill": "unverified until the weekly report shows it beating persistence and climatology",
        "calibration": ("adopted for " + ", ".join(f"{h} h" for h in sorted(res.calibration))
                        if res is not None and res.calibration else "off: waiting for verification data at the house gauge"),
        "catchment": ("ESTIMATE" if catch_gal_per_in is not None else "not available: needs the house rain gauge and cistern")
                     if settings.catchment.enabled else "no cistern at this site",
        "forecast_rain_24h": ((f"bias-corrected (MOS {forecast_24h['version']}); raw median {forecast_24h.get('raw_median_mm')} mm"
                               if forecast_24h and forecast_24h.get("mode") == "corrected"
                               else "raw multi-model median, NOT corrected (Phase 2 MOS still learning)")),
        "chance_24h": (forecast_24h or {}).get("probs"),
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
              "skill": skill is not None}
    return {"state": st, "attributes": attrs, "layers": layers}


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
        if not nowcast_on and ("nowcast" in e.layers or e.object_id.startswith("nowcast_")):
            continue                      # no nowcast at this site
        avail = [{"topic": f"{base}/status"}] + [{"topic": f"{base}/{layer}/availability"} for layer in e.layers]
        cfg = {
            # default_entity_id replaced object_id in HA 2025.10 (Figtree runs 2026.11).
            "name": e.name, "unique_id": f"{prefix}_{e.object_id}",
            "default_entity_id": f"{e.component}.{prefix}_{e.object_id}",
            "state_topic": f"{base}/state",
            "value_template": "{{ value_json.%s }}" % e.field,
            "json_attributes_topic": f"{base}/attributes",
            "availability": avail, "availability_mode": "all", "device": device,
        }
        for k, v in (("unit_of_measurement", e.unit), ("device_class", e.device_class),
                     ("state_class", e.state_class), ("icon", e.icon)):
            if v:
                cfg[k] = v
        if e.precision is not None:
            cfg["suggested_display_precision"] = e.precision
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
        self._frame_time = None

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if getattr(reason_code, "is_failure", False):
            log.error("MQTT connect refused: %s", reason_code)
            return
        log.info("MQTT connected")
        self.announce()
        if self._last_payload is not None:
            self._send(self._last_payload)

    def announce(self) -> None:
        for topic, cfg in discovery_payloads(self.s).items():
            self.c.publish(topic, json.dumps(cfg), qos=1, retain=True)
        self.c.publish(f"{self.base}/status", "online", qos=1, retain=True)

    def publish_nowcast(self, res: NowcastResult | None) -> dict:
        """Publish the state; `res` is None at a site without a nowcast."""
        ex = self.extras()
        catch, fc24 = ex[0], ex[1]
        skill = ex[2] if len(ex) > 2 else None
        payload = build_state(res, self.s, catch, fc24, skill=skill)
        self._frame_time = res.frame_time if res is not None else None
        self._last_payload = payload
        self._send(payload)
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

    def _send(self, payload: dict) -> None:
        for layer, ok in payload["layers"].items():
            self.c.publish(f"{self.base}/{layer}/availability", "online" if ok else "offline", qos=1, retain=True)
        self.c.publish(f"{self.base}/attributes", json.dumps(payload["attributes"]), qos=1, retain=True)
        self.c.publish(f"{self.base}/state", json.dumps(payload["state"]), qos=1, retain=True)

    def close(self) -> None:
        try:
            self.c.publish(f"{self.base}/status", "offline", qos=1, retain=True).wait_for_publish(2)
        except Exception:
            pass
        self.c.loop_stop()
        self.c.disconnect()


def extras_from_db(settings: Settings, db):
    """Catchment ratio, the raw 24 h multi-model median and the 1 h nowcast
    skill (recomputed at most hourly), for publishing."""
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
        try:
            now = utcnow()
            runs = [r for r in db.latest_runs(settings.forecast_models())
                    if (now - r["fetched_at"]).total_seconds() < settings.web.forecast_max_age_minutes * 60]
            if runs:
                vals = db.run_values([r["run_id"] for r in runs], ["precipitation"])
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
            if corr is not None:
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
        return catch, fc, cache["skill"]

    return get
