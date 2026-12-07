"""ARPEGE as WRF's parent, offline: a fake object store serving global
packets made of synthetic GRIB2 messages laid out like the real ones
(fields, level types and codes as read from the 2026-12-07 00 UTC run)."""

from datetime import UTC, datetime
from pathlib import Path

import eccodes
import httpx
import numpy as np
import pytest

from nevis_forecast.wrf import arpege, config as wcfg, experiments as wx, namelist, runner, vtables
from nevis_forecast.wrf.domain import place

ROOT = Path(__file__).resolve().parents[1]
CYCLE = datetime(2026, 12, 7, 0, tzinfo=UTC)
BOX = {"north": 24.25, "south": 9.75, "west": 289.75, "east": 306.25}


@pytest.fixture(autouse=True)
def wrf_home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEVIS_WRF_HOME", str(tmp_path / "wrf-home"))


def message(disc, cat, num, level_type, level, hour, values=None) -> bytes:
    """A global 0.25° GRIB2 message (constant field unless `values`: then
    it is a few MB, so only where the values matter)."""
    h = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        for k, v in (("discipline", disc), ("gridType", "regular_ll"), ("Ni", 1440), ("Nj", 721),
                     ("latitudeOfFirstGridPointInDegrees", 90.0), ("longitudeOfFirstGridPointInDegrees", 0.0),
                     ("latitudeOfLastGridPointInDegrees", -90.0), ("longitudeOfLastGridPointInDegrees", 359.75),
                     ("iDirectionIncrementInDegrees", 0.25), ("jDirectionIncrementInDegrees", 0.25),
                     ("jScansPositively", 0), ("parameterCategory", cat), ("parameterNumber", num),
                     ("typeOfFirstFixedSurface", level_type), ("scaleFactorOfFirstFixedSurface", 0),
                     ("scaledValueOfFirstFixedSurface", int(level)), ("forecastTime", hour),
                     ("packingType", "grid_simple")):
            eccodes.codes_set(h, k, v)
        eccodes.codes_set_values(h, np.full(1440 * 721, 1.0) if values is None else values)
        return eccodes.codes_get_message(h)
    finally:
        eccodes.codes_release(h)


LEVELS = [100, 1000, 5000, 50000, 85000, 100000]       # Pa; 1 and 10 hPa are above the model top


def packets(drop=None) -> dict[str, bytes]:
    """The 000H024H packets for hours 0–6 (the real ones go to 24 h), with
    fields WRF does not use in between, as in the real files."""
    ip1, sp1, sp2 = [], [], []
    for hour in range(0, 7):
        if hour % 3 == 0:                                         # IP1 is 3-hourly
            for (c, n) in ((0, 0), (1, 1), (2, 2), (2, 3), (3, 4)):
                ip1 += [message(0, c, n, 100, p, hour) for p in LEVELS]
        sp1 += [message(0, 2, 22, 103, 10, hour),                 # gusts: not wanted
                message(0, 3, 1, 101, 0, hour), message(0, 0, 0, 103, 2, hour), message(0, 1, 1, 103, 2, hour),
                message(0, 2, 2, 103, 10, hour), message(0, 2, 3, 103, 10, hour)]
        sp2 += [message(0, 3, 0, 1, 0, hour), message(0, 0, 0, 1, 0, hour), message(0, 0, 0, 103, 2, hour)]
    sp2.insert(0, message(0, 3, 6, 1, 0, 0))                     # terrain, at 0 h only
    if drop:
        sp1 = [m for m in sp1 if (lambda h: (h.category, h.number, h.hour))(arpege.parse_header(m[:200])) != drop]
    return {arpege.file_key(CYCLE, p, "000H024H"): b"".join(ms) for p, ms in (("IP1", ip1), ("SP1", sp1), ("SP2", sp2))}


def store(files: dict[str, bytes], seen: list | None = None) -> httpx.Client:
    def handler(req: httpx.Request):
        key = req.url.path.lstrip("/")
        if key not in files:
            return httpx.Response(404)
        data = files[key]
        a, b = (int(x) for x in req.headers["range"].split("=")[1].split("-"))
        if seen is not None:
            seen.append((key, a, b))
        return httpx.Response(206, content=data[a:b + 1], headers={"content-range": f"bytes {a}-{b}/{len(data)}"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def read(path: Path) -> list[dict]:
    out = []
    with path.open("rb") as fh:
        while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
            try:
                out.append({k: eccodes.codes_get(h, k) for k in (
                    "parameterCategory", "parameterNumber", "typeOfFirstFixedSurface", "level", "forecastTime",
                    "Ni", "Nj", "packingType", "latitudeOfFirstGridPointInDegrees",
                    "longitudeOfFirstGridPointInDegrees")})
                out[-1]["typeOfFirstFixedSurface"] = eccodes.codes_get_long(h, "typeOfFirstFixedSurface")
            finally:
                eccodes.codes_release(h)
    return out


def test_file_names_and_packets():
    assert arpege.file_key(CYCLE, "IP1", "025H048H") == (
        "pnt/2026-12-07T00:00:00Z/arpege/025/IP1/arpege__025__IP1__025H048H__2026-12-07T00:00:00Z.grib2")
    assert [arpege.range_for(h) for h in (0, 24, 27, 54)] == ["000H024H", "000H024H", "025H048H", "049H072H"]
    assert arpege.file_name(CYCLE, 6) == "arpege.t00z.f006.grib2"
    with pytest.raises(ValueError):
        arpege.range_for(105)


def test_header_reads_field_level_and_hour():
    h = arpege.parse_header(message(0, 3, 4, 100, 50000, 3)[:2048], offset=7)
    assert (h.offset, h.discipline, h.category, h.number, h.level_type, h.level, h.hour) == (7, 0, 3, 4, 100, 50000, 3)
    assert arpege.parse_header(b"JUNK" * 10) is None


def test_crop_cuts_the_box_and_repacks_simply():
    lat = np.repeat(np.linspace(90, -90, 721), 1440)
    lon = np.tile(np.arange(1440) * 0.25, 721)
    out = arpege.crop(message(0, 0, 0, 1, 0, 0, lat * 1000 + lon), BOX, hour=6)
    h = eccodes.codes_new_from_message(out)
    try:
        v = eccodes.codes_get_values(h).reshape(eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni"))
        assert eccodes.codes_get(h, "packingType") == "grid_simple" and eccodes.codes_get(h, "forecastTime") == 6
        assert v.shape == (59, 67)
        assert v[0, 0] == pytest.approx(24.25 * 1000 + 289.75, abs=0.01)
        assert v[-1, -1] == pytest.approx(9.75 * 1000 + 306.25, abs=0.01)
    finally:
        eccodes.codes_release(h)


def test_box_matches_the_gfs_filter_request():
    b = arpege.box_from_bounds({"south": 12.912, "north": 21.001, "west": -67.079, "east": -56.921}, 3.0)
    assert b == {"north": 24.0, "south": 10.0, "west": 290.0, "east": 306.0}


def test_fetch_writes_one_cut_file_per_lead(tmp_path):
    seen = []
    files = arpege.fetch(wcfg.Arpege(workers=2), CYCLE, 6, 3, BOX, tmp_path, client=store(packets(), seen),
                         sleep=lambda s: None)
    assert [f.name for f in files] == ["arpege.t00z.f000.grib2", "arpege.t00z.f003.grib2", "arpege.t00z.f006.grib2"]
    for lead, f in zip((0, 3, 6), files):
        msgs = read(f)
        assert {m["forecastTime"] for m in msgs} == {lead}
        assert all(m["Ni"] == 67 and m["Nj"] == 59 and m["packingType"] == "grid_simple" for m in msgs)
        plevels = sorted({m["level"] for m in msgs if m["typeOfFirstFixedSurface"] == 100})
        assert plevels == [50, 500, 850, 1000]                          # hPa, from 50 down; 1 and 10 hPa dropped
        assert len(msgs) == 5 * 4 + 5 + 3                               # pressure levels, SP1, SP2 (with terrain)
        assert sum(1 for m in msgs if (m["parameterCategory"], m["parameterNumber"]) == (3, 6)) == 1
    # Already whole: nothing fetched again.
    n = len(seen)
    arpege.fetch(wcfg.Arpege(workers=2), CYCLE, 6, 3, BOX, tmp_path, client=store(packets(), seen))
    assert len(seen) == n


def test_fetch_refuses_a_missing_field(tmp_path):
    with pytest.raises(RuntimeError, match="missing"):
        arpege.fetch(wcfg.Arpege(workers=1), CYCLE, 3, 3, BOX, tmp_path,
                     client=store(packets(drop=(3, 1, 3))), sleep=lambda s: None)
    assert not list(tmp_path.glob("*.grib2"))


def test_vtables_share_no_field_and_arpege_has_what_metgrid_needs():
    def names(t):
        return {line.split("|")[4].strip() for line in t.splitlines()[3:] if line.count("|") > 10}
    a, s = names(vtables.ARPEGE), names(vtables.GFS_SOIL)
    assert not a & s
    # HGT must have its own row: ungrib makes it from GEOPT but only writes
    # out what the table names (metgrid failed without it on the PC).
    assert {"TT", "UU", "VV", "RH", "GEOPT", "HGT", "PSFC", "PMSL", "SKINTEMP", "SOILHGT"} <= a
    assert {"LANDSEA", "SM000010", "ST100200"} <= s and "SOILHGT" not in s


@pytest.fixture
def cfg(tmp_path):
    c = wcfg.load(ROOT / "config" / "wrf.yaml")
    return c.model_copy(update={"work_dir": str(tmp_path / "work"), "geog_dir": str(tmp_path / "geog")})


def test_gfs_parent_namelist_is_unchanged(cfg):
    w = namelist.wps(cfg, place(cfg), CYCLE, "/work/static/x")
    assert "prefix                       = 'FILE'," in w and "fg_name                      = 'FILE'," in w


def test_arpege_parent_runs_two_ungrib_passes(cfg):
    c = cfg.model_copy(update={"parent": "arpege"})
    w = namelist.wps(c, place(c), CYCLE, "/work/static/x")
    assert "fg_name                      = 'ARP', 'GFS'," in w
    r = runner.Runner(c, CYCLE, dry_run=True)
    r.run(17.15, -62.58, steps=["fetch", "ungrib", "metgrid"])
    joined = "\n".join(r.commands)
    assert "fetch ARPEGE" in joined
    assert joined.index("Vtable.GFS_SOIL") < joined.index("Vtable.ARPEGE") < joined.index("metgrid.exe")
    assert "link_grib.csh arpege/arpege.t*" in joined
    # Its own METGRID.TBL, with GEOPT not written to met_em.
    assert "opt_metgrid_tbl_path         = './'," in w
    assert "name=GEOPT" in joined and "output=no" in joined and joined.index("name=GEOPT") < joined.index("metgrid.exe")


def test_experiment_can_switch_the_parent(cfg):
    spec = {"lead_hours": 24, "experiments": {"F_arpege": {"about": "x", "parent": "arpege"},
                                              "Z": {"about": "y"}}}
    assert wx.configure(cfg, spec, "F_arpege").parent == "arpege"
    assert wx.configure(cfg, spec, "Z").parent == "gfs"
    with pytest.raises(ValueError):
        wx.configure(cfg, {"experiments": {"bad": {"parent": "icon"}}}, "bad")
