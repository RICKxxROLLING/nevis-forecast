"""AROME-Antilles logging, offline: a fake object store serving files built
from a real rain message cut out of the 2026-11-11 12 UTC run."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from nevis_forecast.config import load_settings
from nevis_forecast.obs import arome

FIX = Path(__file__).parent / "fixtures" / "arome"
TP = (FIX / "tp_003H_20261111T12.grib2").read_bytes()
TINY = (FIX / "tsnowp_207B.grib2").read_bytes()
S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
RUN = datetime(2026, 11, 11, 12, tzinfo=UTC)


def cfg(**kw):
    c = S.arome.model_copy(deep=True)
    c.max_lead_h = 3
    c.workers = 2
    c.constants_url = "https://store.test/constants.grib2"
    c.base_url = "https://store.test"
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def store(c, hours, body=lambda h: TINY + TP + TINY, broken=()):
    """A fake bucket: listing plus range reads, like the real one."""
    files = {arome.file_key(c, RUN, h): body(h) for h in hours}

    def handler(req: httpx.Request):
        if req.url.path == "/" and req.url.params.get("list-type") == "2":
            prefix = req.url.params["prefix"]
            items = "".join(f"<Contents><Key>{k}</Key><Size>{len(v)}</Size></Contents>"
                            for k, v in files.items() if k.startswith(prefix))
            return httpx.Response(200, text=f"<ListBucketResult><IsTruncated>false</IsTruncated>{items}</ListBucketResult>")
        if req.url.path == "/constants.grib2":
            return httpx.Response(404)
        key = req.url.path.lstrip("/")
        if key not in files:
            return httpx.Response(404)
        data = files[key]
        if any(f"__{h:03d}H__" in key for h in broken):
            data = b"JUNK" * 300
        a, b = req.headers["range"].split("=")[1].split("-")
        return httpx.Response(206, content=data[int(a):int(b) + 1])

    return httpx.Client(transport=httpx.MockTransport(handler))


class DB:
    def __init__(self, have=()):
        self.have, self.stored = set(have), []

    def has_run(self, model, t):
        return t in self.have

    def insert_forecast_run(self, run, values):
        self.stored.append((run, values))
        return len(self.stored)


def test_header_parsing_finds_the_rain_message_among_others():
    assert arome.parse_header(TP) == {"discipline": 0, "length": len(TP), "category": 1, "number": 52}
    assert arome.parse_header(b"not a grib") is None
    c = store(cfg(), [1])
    url = f"https://store.test/{arome.file_key(cfg(), RUN, 1)}"
    locs = arome.find_messages(c, url, len(TINY + TP + TINY), {(0, 1, 52): "tp"})
    assert locs == {"tp": (len(TINY), len(TP))}


def test_decode_points_reads_the_grid_at_nevis():
    vals, g = arome.decode_points(TP, {"house": (17.15, -62.58), "far": (12.0, -70.0)})
    assert g["shortName"] == "tp" and (g["Ni"], g["Nj"]) == (945, 529)
    assert vals["house"] is not None and vals["house"] >= 0
    assert arome.grid_point(g, 17.15, -62.58) == (17.15, -62.575)
    with pytest.raises(ValueError, match="outside"):
        arome.decode_points(TP, {"x": (30.0, -62.0)})


def test_deaccumulation_never_merges_hours_across_a_gap():
    acc = {1: 1.0, 2: 3.0, 4: 6.0, 5: 6.0}
    assert arome.deaccumulate(acc, [1, 2, 3, 4, 5]) == {1: 1.0, 2: 2.0, 3: None, 4: None, 5: 0.0}
    assert arome.deaccumulate({1: 0.5, 2: 0.4}, [1, 2]) == {1: 0.5, 2: 0.0}   # rounding noise never negative


def test_candidate_runs_are_recent_synoptic_times():
    now = datetime(2026, 11, 11, 13, 37, tzinfo=UTC)
    assert arome.candidate_runs(cfg(), now) == [RUN, RUN - timedelta(hours=6), RUN - timedelta(hours=12)]
    # 22:13, 18 UTC not yet published: 12 UTC must still be in reach.
    assert RUN in arome.candidate_runs(cfg(), datetime(2026, 11, 11, 22, 13, tzinfo=UTC))


def test_complete_run_is_stored_once_with_init_and_issue_times():
    c, db = cfg(), DB()
    now = RUN + timedelta(hours=3, minutes=37)
    out = arome.log_arome(c, S.site, db, client=store(c, [0, 1, 2, 3]), now=now)
    assert out["status"] == "stored" and out["values"] == 3
    run, values = db.stored[0]
    assert run["provider"] == "meteo-france" and run["model"] == "arome_antilles"
    assert run["model_init_time"] == RUN and run["fetched_at"] == now.replace(microsecond=0)
    assert [t for _, t, _ in values] == [RUN + timedelta(hours=h) for h in (1, 2, 3)]
    # Same accumulation every hour in the fake store: all the rain is in hour 1.
    assert values[1][2] == 0 and values[2][2] == 0
    db.have.add(RUN)
    assert arome.log_arome(c, S.site, db, client=store(c, [0, 1, 2, 3]), now=now)["status"] == "current"


def test_partial_run_waits_and_never_falls_back_to_an_older_one():
    c, db = cfg(), DB()
    out = arome.log_arome(c, S.site, db, client=store(c, [0, 1]), now=RUN + timedelta(hours=2))
    assert out["status"] == "waiting" and out["missing_hours"] == 2 and db.stored == []


def test_unreadable_run_is_not_stored():
    """An empty run would be scored as a forecast of no rain."""
    c, db = cfg(), DB()
    out = arome.log_arome(c, S.site, db, client=store(c, [1, 2, 3], broken=(1, 2, 3)), now=RUN + timedelta(hours=4))
    assert out["status"] == "incomplete" and db.stored == []


def test_wrong_code_is_caught_by_short_name():
    c = cfg()
    c2 = store(c, [1, 2, 3], body=lambda h: TINY + TINY)   # no tp at all
    out = arome.log_arome(c, S.site, DB(), client=c2, now=RUN + timedelta(hours=4))
    assert out["status"] == "incomplete"


def test_arome_joins_the_scored_models_in_fixed_order():
    assert S.forecast_models() == S.open_meteo.models + ["arome_antilles"]
    s = S.model_copy(deep=True)
    s.arome.enabled = False
    assert s.forecast_models() == S.open_meteo.models
