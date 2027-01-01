"""The service must keep logging forecasts whatever Home Assistant does, and
expected failures must read as one clear line, not a traceback."""

import asyncio
from pathlib import Path

import pytest

from nevis_forecast import cli
from nevis_forecast.config import load_settings
from nevis_forecast.obs.ha_client import HAEntityMissing, HATokenError
from nevis_forecast.obs.ingest import catchment_missing_keys
from nevis_forecast.obs.service import Service

CONFIG = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"
S = load_settings(CONFIG)


class FlakyIngestor:
    """Fails like a missing entity, then a bad token, then works."""

    def __init__(self, stop):
        self.calls = 0
        self.stop = stop

    async def run_live(self, stop):
        self.calls += 1
        if self.calls == 1:
            raise HAEntityMissing("sensor.x does not exist")
        if self.calls == 2:
            raise HATokenError("HTTP 401")
        stop.set()


async def test_supervisor_survives_ha_failures(tmp_path):
    svc = Service.__new__(Service)
    svc.s = S.model_copy(update={"storage": S.storage.model_copy(update={"data_path": str(tmp_path)})})
    svc.stop = asyncio.Event()
    svc.exit_code = 0
    svc.status = {"jobs": {}}
    ing = FlakyIngestor(svc.stop)
    await asyncio.wait_for(svc.supervise_live(ing, retry_s=0.01), timeout=5)
    assert ing.calls == 3
    assert svc.exit_code == 0          # HA trouble never stops the service
    assert svc.status["jobs"]["ha_live"]["ok"] is False
    assert "401" in svc.status["jobs"]["ha_live"]["detail"]


def test_catchment_has_its_house_sensors():
    # The shipped config has the Tempest's rain_today and the cistern's volume and caught-today total.
    assert catchment_missing_keys(S.home_assistant) == []


def test_scored_at_the_house_tempest():
    assert S.pairing["precipitation"] == "rain_rate"
    assert S.verification.calibration.require_key == "rain_rate"
    assert S.scoring_point() == "house"


def test_cli_prints_one_line_not_traceback(monkeypatch, capsys):
    monkeypatch.setenv("NEVIS_CONFIG", str(CONFIG))
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    monkeypatch.chdir(CONFIG.parent)  # no .env here
    rc = cli.main(["check-entities"])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("error: HA_URL and HA_TOKEN must be set")
    assert "Traceback" not in err
