"""Antilles radar archive: saves each new frame once, as delivered, and only
where the mosaic covers the site."""

import asyncio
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


def _flaky(inner: httpx.Client, failures: list, calls: list) -> httpx.Client:
    """Fails the first requests as listed (a status, or an exception), then behaves."""
    def handler(req: httpx.Request):
        calls.append(str(req.url))
        if failures:
            f = failures.pop(0)
            if isinstance(f, int):
                return httpx.Response(f)
            raise f
        return inner._transport.handle_request(req)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_retries_a_refusal_and_a_500_within_the_run(tmp_path):
    calls, waits = [], []
    c = _flaky(_client("2026-11-30T16:30:00Z", []), [httpx.ConnectError("[Errno 111] Connection refused"), 500], calls)
    out = mfradar.archive_once(MfRadar(), Secrets(meteofrance_api_key=SecretStr("k")), tmp_path, c, sleep=waits.append)
    assert len(out["saved"]) == 8
    assert waits == [5, 15]
    assert calls[0] == calls[1] == calls[2]


def test_retries_are_few_and_shared_by_the_run(tmp_path):
    calls, waits = [], []
    c = _flaky(_client("2026-11-30T16:30:00Z", []), [500] * 50, calls)
    with pytest.raises(mfradar.Unavailable, match="HTTP 500"):
        mfradar.archive_once(MfRadar(), Secrets(meteofrance_api_key=SecretStr("k")), tmp_path, c, sleep=waits.append)
    assert len(calls) == 3 and waits == [5, 15]


@pytest.mark.parametrize("status", [401, 404, 429])
def test_does_not_retry_when_asking_again_would_not_help(tmp_path, status):
    calls, waits = [], []
    c = _flaky(_client("2026-11-30T16:30:00Z", []), [status], calls)
    with pytest.raises(httpx.HTTPStatusError):
        mfradar.archive_once(MfRadar(), Secrets(meteofrance_api_key=SecretStr("k")), tmp_path, c, sleep=waits.append)
    assert len(calls) == 1 and waits == []


@pytest.mark.parametrize(("listed", "now", "want"), [
    # As seen on 30 Nov and 31 Dec 2026: the day rolls over, the month doesn't.
    ("2026-11-01T00:00", "2026-11-30T23:55", "2026-12-01T00:00"),
    ("2026-12-01T00:00", "2026-12-31T23:56", "2027-01-01T00:00"),
    ("2026-12-01T00:00", "2027-01-01T00:00", "2027-01-01T00:00"),
    ("2027-02-01T00:00", "2027-02-28T23:56", "2027-03-01T00:00"),
    # Right already: left alone.
    ("2027-01-01T00:05", "2027-01-01T00:01", "2027-01-01T00:05"),
    ("2027-01-01T00:00", "2026-12-31T23:56", "2027-01-01T00:00"),
    ("2026-12-15T00:00", "2026-12-14T23:56", "2026-12-15T00:00"),
    # Old, but not by exactly this fault: not ours to guess.
    ("2026-12-01T00:00", "2026-12-20T10:00", "2026-12-01T00:00"),
])
def test_first_of_the_month_sweeps_get_the_right_month(listed, now, want):
    t = lambda s: datetime.fromisoformat(s).replace(tzinfo=UTC)  # noqa: E731
    assert mfradar.sweep_time(t(listed), t(now)) == t(want)


def test_a_misdated_sweep_is_saved_even_if_last_months_name_is_taken(tmp_path):
    first = datetime(2026, 12, 1, tzinfo=UTC)
    old = mfradar.sweep_path(tmp_path, 90, "PAG", "A", first)
    old.parent.mkdir(parents=True)
    old.write_bytes(b"december")
    out = mfradar.archive_once(MfRadar(products=[]), Secrets(meteofrance_api_key=SecretStr("k")), tmp_path,
                               _client("2026-12-01T00:00:00Z", []), now=datetime(2026, 12, 31, 23, 56, tzinfo=UTC))
    assert out["saved"] == [f"st90_PAG_{t}_202701010000.bufr.gz" for t in "ABCDEF"]
    assert old.read_bytes() == b"december"


@pytest.mark.parametrize(("error", "level", "traceback"), [
    (mfradar.Unavailable("HTTP 500 for x"), "WARNING", False),
    (RuntimeError("a bug"), "ERROR", True),
])
def test_only_real_faults_log_a_traceback(monkeypatch, caplog, error, level, traceback):
    from nevis_forecast.obs import service

    recorded = []
    svc = service.Service.__new__(service.Service)
    svc.s = None
    svc._record = lambda *a: recorded.append(a)
    monkeypatch.setattr(service, "check_disk", lambda s: None)

    def boom():
        raise error
    asyncio.run(svc._job("mf_radar", boom))
    (rec,) = [r for r in caplog.records if "mf_radar" in r.getMessage()]
    assert rec.levelname == level and bool(rec.exc_info) == traceback
    assert recorded == [("mf_radar", False, str(error))]
