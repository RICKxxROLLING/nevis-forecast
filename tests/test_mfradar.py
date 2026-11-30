"""Antilles radar archive: saves each new frame once, as delivered, and only
where the mosaic covers the site."""

from datetime import UTC, datetime

import httpx
import pytest
from pydantic import SecretStr

from nevis_forecast.config import MfRadar, Secrets, Site
from nevis_forecast.obs import mfradar

BASE = "https://public-api.meteofrance.fr/public/DPRadar/v1"
H5 = b"\x89HDF\r\n\x1a\n" + b"x" * 2000
GZ = b"\x1f\x8b\x08\x00" + b"y" * 2000


def _client(valid: str, calls: list, lame_body=H5):
    def handler(req: httpx.Request):
        calls.append(str(req.url))
        assert req.headers["apikey"] == "k"
        path = req.url.path
        if path.endswith("/stations/90/observations/PAG"):
            return httpx.Response(200, json={"links": [{"href": f"{BASE}/stations/90/observations/PAG", "rel": "self"}] + [
                {"href": f"{BASE}/stations/90/observations/PAG/produit?tour_antenne={t}", "validity_time": valid}
                for t in "ABCDEFH"]})
        if path.endswith("/stations/90/observations/PAG/produit"):
            return httpx.Response(200, content=GZ)
        if path.endswith("/observations/LAME_D_EAU") or path.endswith("/observations/REFLECTIVITE"):
            obs = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={"links": [
                {"href": f"{BASE}/mosaiques/ANTILLES/observations/{obs}", "rel": "self"},
                {"href": f"{BASE}/mosaiques/ANTILLES/observations/{obs}/produit?maille=1000", "validity_time": valid},
                {"href": f"{BASE}/mosaiques/ANTILLES/observations/{obs}/produit?maille=500", "validity_time": valid},
            ]})
        if "LAME_D_EAU/produit" in path + "?" + req.url.query.decode():
            assert req.url.params["maille"] == "500"
            return httpx.Response(200, content=lame_body)
        if "REFLECTIVITE/produit" in path:
            assert req.url.params["maille"] == "1000"
            return httpx.Response(200, content=GZ)
        return httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_saves_each_frame_once(tmp_path):
    calls: list = []
    sec = Secrets(meteofrance_api_key=SecretStr("k"))
    out = mfradar.archive_once(MfRadar(), sec, tmp_path, _client("2026-11-30T16:30:00Z", calls))
    assert sorted(out["saved"])[:2] == ["LAME_D_EAU_500_202611301630.h5", "REFLECTIVITE_1000_202611301630.gz"]
    assert sorted(out["saved"])[2:] == [f"st90_PAG_{t}_202611301630.bufr.gz" for t in "ABCDEF"]   # H isn't Le Moule's
    p = mfradar.frame_path(tmp_path, "LAME_D_EAU", 500, datetime(2026, 11, 30, 16, 30, tzinfo=UTC), ".h5")
    assert p.read_bytes() == H5 and p.parent == tmp_path / "2026" / "11" / "30"
    n = len(calls)
    again = mfradar.archive_once(MfRadar(), sec, tmp_path, _client("2026-11-30T16:30:00Z", calls))
    assert again == {"saved": [], "already_had": 8}
    assert len(calls) - n == 3                      # listings only, no downloads
    assert not list(tmp_path.rglob("*.part"))


def test_rejects_an_error_page_and_keeps_nothing(tmp_path):
    sec = Secrets(meteofrance_api_key=SecretStr("k"))
    with pytest.raises(RuntimeError, match="unexpected response"):
        mfradar.archive_once(MfRadar(), sec, tmp_path, _client("2026-11-30T16:35:00Z", [], lame_body=b"<html>oops</html>" * 100))
    assert not list(tmp_path.rglob("*.h5"))


def test_needs_a_key(tmp_path):
    with pytest.raises(RuntimeError, match="METEOFRANCE_API_KEY"):
        mfradar.archive_once(MfRadar(), Secrets(meteofrance_api_key=None), tmp_path, _client("x", []))


def test_only_sites_inside_the_mosaic():
    assert mfradar.covers(Site(name="Nevis", latitude=17.15, longitude=-62.58, timezone="America/St_Kitts"))
    assert not mfradar.covers(Site(name="Beach", latitude=36.0, longitude=-75.7, timezone="America/New_York"))
