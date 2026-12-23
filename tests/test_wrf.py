"""Phase 3 trial scaffold: domain layout, namelists, GFS download, the
1 km output → house-point forecast, and a dry run of a whole cycle."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import h5py
import httpx
import numpy as np
import pytest

from nevis_forecast.wrf import config as wcfg, gfs, namelist, post, runner
from nevis_forecast.wrf.domain import outer_time_step, place

ROOT = Path(__file__).resolve().parents[1]
CYCLE = datetime(2026, 11, 23, 0, tzinfo=UTC)
# Public points only: the island centre, and the corners of St Kitts–Nevis.
ISLAND = (17.15, -62.58)
FEDERATION = [(17.42, -62.86), (17.10, -62.53), (17.42, -62.53), (16.97, -62.86)]


@pytest.fixture(autouse=True)
def wrf_home(tmp_path, monkeypatch):
    """Pause flags and logs in a temporary folder, never ~/nevis-wrf."""
    home = tmp_path / "wrf-home"
    monkeypatch.setenv("NEVIS_WRF_HOME", str(home))
    return home


@pytest.fixture
def cfg(tmp_path):
    c = wcfg.load(ROOT / "config" / "wrf.yaml")
    return c.model_copy(update={"work_dir": str(tmp_path / "work"), "geog_dir": str(tmp_path / "geog")})


def test_config_loads_and_is_off(cfg):
    assert not cfg.enabled and [d.dx_km for d in cfg.domains] == [9, 3, 1] and cfg.store.model == "wrf_1km"


def test_bad_nest_ratio_is_refused():
    d = [{"name": "a", "dx_km": 9, "e_we": 121, "e_sn": 101, "center": [17, -62]},
         {"name": "b", "dx_km": 4, "e_we": 101, "e_sn": 101, "center": [17, -62]}]
    with pytest.raises(ValueError, match="whole number"):
        wcfg.WrfConfig(domains=d, store={"domain": "d02"})
    d[1] = {"name": "b", "dx_km": 3, "e_we": 101, "e_sn": 101, "center": [17, -62]}
    with pytest.raises(ValueError, match="multiple of the ratio"):
        wcfg.WrfConfig(domains=d, store={"domain": "d02"})


def test_layout_nests_fit_and_cover_the_islands(cfg):
    lay = place(cfg)
    d1, d2, d3 = lay.domains
    assert (d2.ratio, d3.ratio) == (3, 3) and (d2.parent, d3.parent) == (1, 2)
    # Each nest wholly inside its parent.
    for par, ch in ((d1, d2), (d2, d3)):
        assert par.x0 < ch.x0 and ch.x0 + ch.width_km < par.x0 + par.width_km
        assert par.y0 < ch.y0 and ch.y0 + ch.height_km < par.y0 + par.height_km
    # The whole federation inside the 1 km domain with 10 km to spare,
    # and at least 25 km of sea upwind (east) of Nevis.
    assert all(d3.contains(lay.projection, *p, margin_km=10) for p in FEDERATION)
    x_nevis, _ = lay.projection.xy(*ISLAND)
    assert d3.x0 + d3.width_km - x_nevis >= 25
    assert 3600 % d1.time_step_s == 0 and d3.time_step_s == d1.time_step_s / 9


def test_projection_round_trips():
    lay = place(wcfg.load(ROOT / "config" / "wrf.yaml"))
    x, y = lay.projection.xy(*ISLAND)
    lat, lon = lay.projection.latlon(x, y)
    assert abs(lat - ISLAND[0]) < 1e-9 and abs(lon - ISLAND[1]) < 1e-9


def test_nest_too_close_to_parent_edge_is_refused(cfg):
    doms = [d.model_copy() for d in cfg.domains]
    doms[2] = doms[2].model_copy(update={"center": (19.0, -64.3)})
    with pytest.raises(ValueError, match="does not fit"):
        place(cfg.model_copy(update={"domains": doms}))


def test_outer_time_step_divides_the_hour():
    assert outer_time_step(9, 5) == 45 and outer_time_step(9, 6) == 50 and 3600 % outer_time_step(7, 6) == 0


def test_namelists_carry_the_layout(cfg):
    lay = place(cfg)
    w = namelist.wps(cfg, lay, CYCLE, "/work/static/x")
    assert "max_dom                      = 3," in w and "map_proj                     = 'mercator'," in w
    assert "i_parent_start               = 1, %d, %d," % (lay.domains[1].i_parent_start,
                                                         lay.domains[2].i_parent_start) in w
    assert "'2026-11-25_06:00:00', '2026-11-23_00:00:00', '2026-11-23_00:00:00'" in w
    assert "dx                           = 9000," in w
    i = namelist.wrf_input(cfg, lay, CYCLE, 34, 4)
    assert "cu_physics                   = 1, 0, 0," in i and "time_step                    = 45," in i
    assert "num_metgrid_levels           = 34," in i and "specified                    = .true., .false., .false.," in i
    assert "dx                           = 9000, 3000, 1000," in i and "run_hours                    = 54," in i
    assert "nocolons                     = .false.," in i


def test_gfs_filter_request():
    p = gfs.filter_params(CYCLE, 6, {"south": 12.9, "north": 21.0, "west": -67.1, "east": -56.9}, 3)
    assert p["file"] == "gfs.t00z.pgrb2.0p25.f006" and p["dir"] == "/gfs.20261123/00/atmos"
    assert (p["bottomlat"], p["toplat"], p["leftlon"], p["rightlon"]) == (9.9, 24.0, -70.1, -53.9)
    assert gfs.leads(48, 3)[:3] == [0, 3, 6] and gfs.leads(48, 3)[-1] == 48 and len(gfs.leads(48, 3)) == 17


def test_gfs_fetch_retries_a_cut_off_file_from_the_fallback(tmp_path):
    good = b"GRIB" + b"\0" * 200 + b"7777"
    seen = []

    def handler(req: httpx.Request):
        seen.append(req.url.host)
        if req.url.host == "nomads.ncep.noaa.gov":
            return httpx.Response(200, content=b"GRIB" + b"\0" * 200)   # cut off: no 7777
        return httpx.Response(200, content=good)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    files = gfs.fetch(wcfg.Gfs(), CYCLE, 6, {"south": 12, "north": 21, "west": -67, "east": -57}, tmp_path,
                      client=client, sleep=lambda s: None)
    assert len(files) == 3 and all(gfs.is_whole_grib(f) for f in files)
    assert "noaa-gfs-bdp-pds.s3.amazonaws.com" in seen
    # Whole files already there are not fetched again.
    n = len(seen)
    gfs.fetch(wcfg.Gfs(), CYCLE, 6, {"south": 12, "north": 21, "west": -67, "east": -57}, tmp_path,
              client=client, sleep=lambda s: None)
    assert len(seen) == n


BOX = {"south": 12, "north": 21, "west": -67, "east": -57}
GOOD = b"GRIB" + b"\0" * 200 + b"7777"


def test_gfs_waits_for_files_not_out_yet_without_using_up_its_tries(tmp_path):
    """The 04:00 UTC start is a few minutes before the last file some nights."""
    asked, slept = {}, []

    def handler(req: httpx.Request):
        f = req.url.params.get("file", "aws")
        asked[f] = asked.get(f, 0) + 1
        late = f.endswith("f006") and asked[f] <= 6          # out after six looks, more than `retries`
        return httpx.Response(404) if late else httpx.Response(200, content=GOOD)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    files = gfs.fetch(wcfg.Gfs(), CYCLE, 6, BOX, tmp_path, client=client, sleep=slept.append,
                      now=CYCLE + timedelta(hours=4))
    assert [f.name[-4:] for f in files] == ["f000", "f003", "f006"] and all(map(gfs.is_whole_grib, files))
    assert asked["gfs.t00z.pgrb2.0p25.f006"] == 7 and "aws" not in asked and slept == [20] * 6
    # Never out: AWS is asked too, and it gives up after wait_minutes.
    slept.clear()
    gone = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    with pytest.raises(RuntimeError, match="unavailable"):
        gfs.fetch(wcfg.Gfs(workers=1), CYCLE, 0, BOX, tmp_path / "b", client=gone, sleep=slept.append,
                  now=CYCLE + timedelta(hours=4))
    assert 3600 <= sum(slept) < 3700


def test_gfs_old_cycle_goes_straight_to_the_full_archive(tmp_path):
    def handler(req: httpx.Request):
        return httpx.Response(404) if "nomads" in req.url.host else httpx.Response(200, content=GOOD)

    slept = []
    gfs.fetch(wcfg.Gfs(), CYCLE, 3, BOX, tmp_path, client=httpx.Client(transport=httpx.MockTransport(handler)),
              sleep=slept.append, now=CYCLE + timedelta(days=20))
    assert slept == []


def test_gfs_drops_a_request_that_crawls_and_asks_again(tmp_path):
    """20 and 22 Dec: single files took 7-25 min without ever failing."""
    import time as _t
    n = []

    class Crawl(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(100):
                _t.sleep(0.05)
                yield b"GRIB"

    def handler(req: httpx.Request):
        n.append(req.url.host)
        return httpx.Response(200, stream=Crawl()) if len(n) == 1 else httpx.Response(200, content=GOOD)

    t0 = _t.monotonic()
    (f,) = gfs.fetch(wcfg.Gfs(file_limit_s=0.2), CYCLE, 0, BOX, tmp_path,
                     client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None,
                     now=CYCLE + timedelta(hours=4))
    assert gfs.is_whole_grib(f) and n == ["nomads.ncep.noaa.gov"] * 2 and _t.monotonic() - t0 < 2


def write_wrfout(run_dir: Path, hours: int = 3, rain_per_hour=(0.0, 1.2, 0.4), domain: str = "d03",
                 lats=None, lons=None) -> None:
    """Tiny 1 km-like grid around the island with hourly accumulated rain."""
    lats = np.linspace(17.0, 17.3, 31) if lats is None else lats
    lons = np.linspace(-62.75, -62.40, 36) if lons is None else lons
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    acc = 0.0
    for h in range(hours + 1):
        if h:
            acc += rain_per_hour[h - 1]
        t = CYCLE + timedelta(hours=h)
        with h5py.File(run_dir / f"wrfout_{domain}_{t:%Y-%m-%d_%H_%M_%S}", "w") as f:   # nocolons
            f["XLAT"] = la[None].astype("f4")
            f["XLONG"] = lo[None].astype("f4")
            f["RAINNC"] = np.full((1,) + la.shape, acc * 0.75, "f4")
            f["RAINC"] = np.full((1,) + la.shape, acc * 0.25, "f4")
            f["HGT"] = (100 + 500 * np.exp(-((la - 17.15) ** 2 + (lo + 62.58) ** 2) / 0.003))[None].astype("f4")
            f["T2"] = np.full((1,) + la.shape, 299.15, "f4")
            f["Q2"] = np.full((1,) + la.shape, 0.016, "f4")
            f["PSFC"] = np.full((1,) + la.shape, 100000.0, "f4")
            f["U10"] = np.full((1,) + la.shape, -6.0, "f4")    # blowing toward the west: an east wind
            f["V10"] = np.zeros((1,) + la.shape, "f4")


def test_post_hourly_rain_and_point_values(tmp_path):
    write_wrfout(tmp_path)
    files = post.out_files(tmp_path, "d03")
    assert len(files) == 4
    pt = post.read_point(files, *ISLAND)
    issued = CYCLE + timedelta(hours=5)
    fr = post.build_run(wcfg.Store(), pt, *ISLAND, CYCLE, issued)
    rain = [v for v in fr.values if v[0] == "precipitation"]
    assert [r[2] for r in rain] == pytest.approx([0.0, 1.2, 0.4], abs=1e-3)
    assert rain[0][1] == CYCLE + timedelta(hours=1)            # valid at the END of the hour
    wd = [v[2] for v in fr.values if v[0] == "wind_direction_10m"]
    assert wd == pytest.approx([90.0] * 3)                       # from the east
    rh = [v[2] for v in fr.values if v[0] == "relative_humidity_2m"][0]
    assert 70 < rh < 90
    assert fr.run["model"] == "wrf_1km" and fr.run["fetched_at"] == issued and fr.run["model_init_time"] == CYCLE
    assert fr.run["grid_elevation"] > 400                        # the peak's cell, not sea


def test_post_refuses_a_point_outside_the_grid(tmp_path):
    write_wrfout(tmp_path, hours=1)
    with pytest.raises(ValueError, match="outside the domain"):
        post.read_point(post.out_files(tmp_path, "d03"), 18.0, -62.58)


def test_dry_run_walks_every_step_in_order(cfg):
    r = runner.Runner(cfg, CYCLE, dry_run=True)
    rec = r.run(*ISLAND, store=lambda d: None)
    joined = "\n".join(r.commands)
    order = [joined.index(x) for x in ("fetch GFS", "geogrid.exe", "ungrib.exe", "metgrid.exe", "real.exe",
                                       "wrf.exe", "post d03")]
    assert order == sorted(order)
    assert "docker run --rm" in joined and "/work/runs/2026112300" in joined and "nevis-wrf:4.6" in joined
    assert rec["status"] == "ok" and rec["within_limit"] is True and rec["limit_seconds"] == cfg.run.lead_hours * 1800


def test_latest_cycle_waits_for_gfs(cfg):
    assert runner.latest_cycle(cfg, datetime(2026, 11, 23, 5, tzinfo=UTC)) == CYCLE
    assert runner.latest_cycle(cfg, datetime(2026, 11, 23, 3, tzinfo=UTC)) == CYCLE - timedelta(days=1)


def test_prune_keeps_the_1km_output(tmp_path):
    for n in ("met_em.d01.x.nc", "wrfout_d01_x", "wrfout_d03_x", "GRIBFILE.AAA", "namelist.input", "run_log.json"):
        (tmp_path / n).write_bytes(b"x" * 10)
    assert runner.prune(tmp_path) == 30
    assert sorted(p.name for p in tmp_path.iterdir()) == ["namelist.input", "run_log.json", "wrfout_d03_x"]


def make_runs(runs: Path, names, mb: int = 1):
    for n in names:
        (runs / n).mkdir(parents=True)
        (runs / n / "wrfout_d03_x").write_bytes(b"x" * mb * 1_000_000)


def test_retain_keeps_the_newest_runs(tmp_path):
    make_runs(tmp_path, [f"202611{d:02d}00" for d in range(10, 20)])
    removed = runner.retain(tmp_path, 7, 100)
    assert removed == ["2026111000", "2026111100", "2026111200"]
    assert sorted(p.name for p in tmp_path.iterdir())[0] == "2026111300"


def test_retain_size_cap_and_never_the_current_run(tmp_path):
    make_runs(tmp_path, ["2026111000", "2026111100", "2026111200"], mb=4)
    cur = tmp_path / "2026111000"
    removed = runner.retain(tmp_path, 7, 0.009, keep=cur)        # 9 MB cap, 12 MB present
    assert removed == ["2026111100"] and cur.is_dir()


def test_good_post_prunes_and_old_runs_go(cfg, tmp_path):
    runs = Path(cfg.work_dir) / "runs"
    make_runs(runs, [f"202611{d:02d}00" for d in range(10, 22)])
    r = runner.Runner(cfg, CYCLE, clock=lambda: CYCLE + timedelta(hours=4))
    r.run_dir.mkdir(parents=True)
    write_wrfout(r.run_dir)
    (r.run_dir / "met_em.d01.x.nc").write_bytes(b"x" * 1000)
    rec = r.run(*ISLAND, steps=["post"])
    assert rec["status"] == "ok" and (r.run_dir / "forecast.json").is_file()
    assert not (r.run_dir / "met_em.d01.x.nc").exists() and rec["pruned_mb"] >= 0
    left = sorted(p.name for p in runs.iterdir())
    assert len(left) == 7 and "2026112300" in left                # this run + the 6 newest before it


def test_store_sends_the_run_and_map_to_the_database(cfg, tmp_path, monkeypatch):
    import gzip
    import json

    import yaml

    from nevis_forecast import cli

    r = runner.Runner(cfg, CYCLE, clock=lambda: CYCLE + timedelta(hours=4))
    r.run_dir.mkdir(parents=True)
    write_wrfout(r.run_dir)
    assert r.run(*ISLAND, steps=["post"])["status"] == "ok"
    # The log as a nightly run leaves it when its store step starts: no total yet.
    r.log_path.write_text(json.dumps({"steps": [{"step": "wrf", "seconds": 22559.0},
                                                {"step": "post", "seconds": 5.2}]}), encoding="utf-8")
    wy = tmp_path / "wrf.yaml"
    wy.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")

    class FakeDb:
        def __init__(self):
            self.runs, self.fields = [], []

        def insert_forecast_run(self, run, values):
            self.runs.append((run, values))
            return 1

        def insert_wrf_field(self, row):
            self.fields.append(row)

    db = FakeDb()
    monkeypatch.setattr(cli, "_db", lambda secrets: db)
    rc = cli.main(["--config", str(ROOT / "config" / "settings.yaml"), "wrf", "store",
                   "--wrf-config", str(wy), "--cycle", "2026112300"])
    assert rc == 0 and len(db.runs) == 1 and len(db.fields) == 1
    run, values = db.runs[0]
    assert run["model"] == "wrf_1km" and isinstance(run["model_init_time"], datetime)
    assert json.loads(gzip.decompress(run["raw_gz"]))["run"]["model"] == "wrf_1km"
    assert values and db.fields[0]["cycle"] == CYCLE
    assert db.fields[0]["detail"]["compute_seconds"] == 22564.2


def test_outer_domain_every_three_hours_the_3km_hourly_for_downscaling(cfg):
    i = namelist.wrf_input(cfg, place(cfg), CYCLE, 34, 4)
    assert "history_interval             = 180, 60, 60," in i


def test_layout_id_ignores_output_settings(cfg):
    d = [x.model_copy(update={"history_minutes": 15}) for x in cfg.domains]
    assert runner.layout_id(cfg) == runner.layout_id(cfg.model_copy(update={"domains": d}))


def test_guadeloupe_downscale_namelists(cfg):
    ds = cfg.downscale[0]
    gl = place(cfg.downscale_layout_config(ds))
    assert [x.spec.name for x in gl.domains] == ["parent-9km", "leewards-3km", "guadeloupe-1km"]
    g = gl.domains[-1]
    b = g.bounds(gl.projection)
    assert b["south"] < 15.85 and b["north"] > 16.55 and b["west"] < -61.8 and b["east"] > -60.8   # all of Guadeloupe
    assert g.contains(gl.projection, 16.314, -61.349)                                             # Le Moule radar
    parent = place(cfg).domains[1]
    nd = namelist.ndown_input(cfg, parent, g, CYCLE, 34, 4)
    assert "max_dom                      = 2," in nd and "e_we                         = 151, 121," in nd
    assert f"i_parent_start               = 1, {g.i_parent_start}," in nd and "time_step                    = 15," in nd
    assert "interval_seconds             = 3600," in nd and "io_form_auxinput2            = 2," in nd
    assert "dx                           = 3000, 1000," in nd and "parent_grid_ratio            = 1, 3," in nd
    one = namelist.downscaled_input(cfg, parent, g, CYCLE, 34, 4)
    assert "max_dom                      = 1," in one and "time_step                    = 5," in one
    assert "e_we                         = 121," in one and "interval_seconds             = 3600," in one
    assert "cu_physics                   = 0," in one and "specified                    = .true.," in one


def test_dry_run_downscales_after_the_store_and_outside_the_limit(cfg):
    stored = []
    r = runner.Runner(cfg, CYCLE, dry_run=True)
    rec = r.run(*ISLAND, store=lambda d: stored.append("main"), store_extra=lambda f, m, d: stored.append(m))
    joined = chr(10).join(r.commands)
    assert joined.index("post d03") < joined.index("post d02 over guadeloupe-1km") < joined.index("ndown.exe")         < joined.rindex("wrf.exe")
    assert "ln -sf ../../FILE:*" in joined and "wrfout_d01_${f#../wrfout_d02_}" in joined
    assert joined.index("-delete") < joined.rindex("wrf.exe")          # links gone before wrf.exe writes
    assert rec["downscale"]["guadeloupe-1km"]["status"] == "ok"
    assert [s["step"] for s in rec["steps"]][-2:] == ["store", "downscale"]


def test_a_failed_downscale_never_fails_the_run(cfg, monkeypatch):
    def boom(self, ds, store_extra=None):
        raise RuntimeError("ndown failed")
    monkeypatch.setattr(runner.Runner, "step_downscale", boom)
    r = runner.Runner(cfg, CYCLE, dry_run=True)
    rec = r.run(*ISLAND, store=lambda d: None)
    assert rec["status"] == "ok" and rec["downscale"]["guadeloupe-1km"] == {"status": "failed", "error": "ndown failed"}


def test_prune_keeps_only_the_downscale_map(tmp_path):
    d = tmp_path / "ds_guadeloupe-1km"
    (d / "real").mkdir(parents=True)
    for n in ("wrfout_d01_x", "wrfinput_d01", "wrfbdy_d01", "fields.npz", "namelist.input", "rsl.error.0000"):
        (d / n).write_bytes(b"x" * 10)
    (d / "real" / "met_em.d03.x.nc").write_bytes(b"x" * 10)
    (tmp_path / "wrfout_d02_x").write_bytes(b"x" * 10)
    runner.prune(tmp_path)
    assert sorted(p.name for p in d.iterdir()) == ["fields.npz", "namelist.input", "real", "rsl.error.0000"]
    assert not list((d / "real").iterdir()) and not (tmp_path / "wrfout_d02_x").exists()


def test_map_fields_hourly_rain_and_terrain(tmp_path):
    write_wrfout(tmp_path)
    view = wcfg.MapView(lat_min=17.05, lat_max=17.25, lon_min=-62.70, lon_max=-62.45, step_deg=0.01)
    f = post.read_fields(post.out_files(tmp_path, "d03"), view)
    assert f["rain_mm"].shape == (3, 21, 26) and len(f["valid_end"]) == 3
    assert f["rain_mm"][1].mean() == pytest.approx(1.2, abs=1e-3)
    assert f["bounds"]["lat_max"] == pytest.approx(17.25) and f["terrain_m"].max() > 400
    # Rows run north → south: the first row is the northern edge.
    code = post.encode_rain(f["rain_mm"])
    assert post.decode_rain(code)[1].mean() == pytest.approx(1.2, rel=0.05)
    post.save_fields(f, tmp_path / "fields.npz")
    row = post.field_row(tmp_path / "fields.npz", CYCLE, CYCLE + timedelta(hours=4), "wrf_1km")
    assert row["shape"] == [21, 26] and len(row["valid_end"]) == 3 and row["valid_end"][0] == CYCLE + timedelta(hours=1)


def test_page_endpoint_shows_the_newest_run_and_rounds_the_house_in_public():
    from fastapi.testclient import TestClient

    from nevis_forecast.config import load_settings
    from nevis_forecast.web.app import create_app
    from nevis_forecast.web.demo import DemoDatabase

    s = load_settings(ROOT / "config" / "settings.yaml")
    app = create_app(s, DemoDatabase(s.forecast_models()), status_path=Path("x.json"), reports_dir=Path("."))
    c = TestClient(app)
    w = c.get("/api/wrf").json()
    assert w["enabled"] and w["status"] == "ok" and len(w["steps"]) == 54 and len(w["house"]) == 54
    n, m = w["shape"]
    assert len(w["terrain"]) == n and len(w["land"][0]) == m
    assert len(__import__("base64").b64decode(w["steps"][0]["data"])) == n * m
    # Beach has no WRF trial.
    b = load_settings(ROOT / "config" / "beach" / "settings.yaml")
    cb = TestClient(create_app(b, DemoDatabase(b.forecast_models()), status_path=Path("x.json"), reports_dir=Path(".")))
    assert cb.get("/api/wrf").json() == {"enabled": False}


def _field(cycle, rain, shape=(45, 53)):
    import gzip

    n, m = shape
    return {"cycle": cycle, "issued_at": cycle + timedelta(hours=7), "model": "wrf_1km",
            "bounds": {"lat_min": 16.98, "lat_max": 17.42, "lon_min": -62.90, "lon_max": -62.38}, "step_deg": 0.01,
            "shape": [n, m], "valid_end": [cycle + timedelta(hours=h) for h in range(1, 49)],
            "rain_u8": gzip.compress(post.encode_rain(rain).tobytes()),
            "terrain_gz": gzip.compress(np.zeros(shape, "float32").tobytes()),
            "land_gz": gzip.compress(np.packbits(np.zeros(shape, bool)).tobytes()), "detail": {}}


def test_lagged_ensemble_compares_the_night_before_on_the_first_day(monkeypatch):
    import base64

    from nevis_forecast.config import load_settings
    from nevis_forecast.web import api

    s = load_settings(ROOT / "config" / "settings.yaml")      # house = the public island centre here
    hj, hi = int(round((17.42 - s.site.latitude) / 0.01)), int(round((s.site.longitude + 62.90) / 0.01))
    new_c = CYCLE + timedelta(days=1)
    new = np.zeros((48, 45, 53), "float32")
    new[9, hj, hi] = 5.0                                       # newest run: rain at the house at +10 h
    before = np.zeros((48, 45, 53), "float32")
    before[33, hj, hi + 2] = 5.0                               # night before, same hour: 2 km east (nearby)
    before[35, hj, hi + 3] = 5.0                               # +12 h: 3 km east (not nearby)
    old = np.zeros((48, 45, 53), "float32")                    # 2 nights before: ends where the newest starts

    class Db:
        def latest_wrf_field(self):
            return self.wrf_fields(1)[0]

        def wrf_fields(self, n):
            rows = [_field(new_c, new), _field(CYCLE, before), _field(CYCLE - timedelta(days=1), old),
                    _field(CYCLE, np.zeros((48, 10, 10), "float32"), shape=(10, 10))]  # another layout: skipped
            return rows[:n]

    monkeypatch.setattr(api, "utcnow", lambda: new_c + timedelta(hours=8))
    w = api.WebData(s, Db()).wrf()
    L = w["lagged"]
    assert [r["cycle"] for r in L["runs"]] == [new_c.isoformat(), CYCLE.isoformat(), (CYCLE - timedelta(days=1)).isoformat()]
    assert L["members"] == [2] * 24 + [1] * 24 and L["agree"][24] is None
    h = L["house"]
    assert h[9]["near"] == 2 and h[9]["earlier_mm"][0] == 0 and w["house"][9]["mm"] == pytest.approx(5.0, abs=0.1)
    assert h[11]["near"] == 0 and h[11]["earlier_mm"] == [0.0, None]     # 3 km away is not "nearby"
    assert h[30]["members"] == 1 and h[30]["earlier_mm"] == [None, None]
    count = np.frombuffer(base64.b64decode(L["agree"][9]), "uint8").reshape(45, 53)
    assert count[hj, hi] == 2 and count[hj, hi + 4] == 1 and count[hj, hi + 5] == 0


def test_page_json_is_compressed():
    from fastapi.testclient import TestClient

    from nevis_forecast.config import load_settings
    from nevis_forecast.web.app import create_app
    from nevis_forecast.web.demo import DemoDatabase

    s = load_settings(ROOT / "config" / "settings.yaml")
    c = TestClient(create_app(s, DemoDatabase(s.forecast_models()), status_path=Path("x.json"), reports_dir=Path(".")))
    r = c.get("/api/wrf", headers={"Accept-Encoding": "gzip"})
    assert r.headers.get("content-encoding") == "gzip" and r.json()["lagged"]["members"][0] >= 2


def test_public_view_rounds_the_house():
    from nevis_forecast.web import public

    w = {"points": {"house": {"lat": 17.123456, "lon": -62.587654}}}
    out = public.wrf(w)
    assert out["points"]["house"]["lat"] == 17.12 and w["points"]["house"]["lat"] == 17.123456


def test_metgrid_levels_read_from_a_classic_netcdf_file(cfg):
    """WPS writes netCDF classic, not HDF5: the level counts must still read."""
    from scipy.io import netcdf_file

    r = runner.Runner(cfg, CYCLE)
    r.run_dir.mkdir(parents=True)
    with netcdf_file(r.run_dir / "met_em.d01.2026-11-23_00:00:00.nc".replace(":", "_"), "w", version=2) as f:
        f.NUM_METGRID_SOIL_LEVELS = 4
        f.createDimension("Time", 1)
        f.createDimension("num_metgrid_levels", 34)
        f.createDimension("south_north", 3)
        f.createDimension("west_east", 4)
        v = f.createVariable("PRES", "f4", ("Time", "num_metgrid_levels", "south_north", "west_east"))
        v[:] = 1.0
    assert r.metgrid_levels() == (34, 4)


def test_container_runs_as_the_calling_user(cfg):
    import os

    r = runner.Runner(cfg, CYCLE, dry_run=True)
    r.exec("true", r.run_dir)
    if hasattr(os, "getuid"):
        assert f"-u {os.getuid()}:{os.getgid()}" in r.commands[0]


def test_thompson_tables_are_cached_then_pruned(cfg, tmp_path):
    run = tmp_path / "run"; run.mkdir()
    cache = tmp_path / "static" / "thompson"
    for n in runner.THOMPSON_TABLES:
        (run / n).write_bytes(b"t" * 100)
    runner.cache_tables(run, cache)
    assert all((cache / n).is_file() for n in runner.THOMPSON_TABLES)
    assert runner.prune(run) == 300 and not any(run.iterdir())
    r = runner.Runner(cfg, CYCLE, dry_run=True)
    r.step_real()
    assert "/work/static/thompson/freezeH2O.dat" in r.commands[0]


def test_the_3km_rain_over_guadeloupe_is_kept_and_stored_first(cfg, tmp_path):
    r = runner.Runner(cfg, CYCLE)
    r.run_dir.mkdir(parents=True)
    write_wrfout(r.run_dir, hours=2, domain="d02", lats=np.linspace(15.7, 16.8, 38), lons=np.linspace(-62.0, -60.6, 48))
    stored = []
    ds = cfg.downscale[0]
    times = {}
    # Only the parent map: stop before the 1 km grid's own steps.
    def stop(*a, **k):
        raise RuntimeError("stop")
    r.exec = stop
    with pytest.raises(RuntimeError):
        r.step_downscale(ds, lambda f, m, d: stored.append((f.name, m, d["domain"])))
    assert stored == [("parent_fields.npz", "wrf_3km_gp", "d02 over guadeloupe-1km")]
    with np.load(r.downscale_dir(ds) / "parent_fields.npz") as z:
        assert z["rain_u8"].shape[0] == 2


def test_namelist_overrides_follow_the_grid_spacing(cfg):
    c = cfg.model_copy(update={"namelist": {"physics": {"bl_mynn_edmf": [1, 1, 0], "cu_physics": [1, 3, 0]},
                                            "dynamics": {"epssm": 0.2}}})
    main = namelist.wrf_input(c, place(c), CYCLE, 34, 4)
    assert "bl_mynn_edmf                 = 1, 1, 0," in main and "cu_physics                   = 1, 3, 0," in main
    assert "epssm                        = 0.2," in main
    gl = place(c.downscale_layout_config(c.downscale[0]))
    nd = namelist.ndown_input(c, place(c).domains[1], gl.domains[-1], CYCLE, 34, 4)
    assert "bl_mynn_edmf                 = 1, 0," in nd and "cu_physics                   = 3, 0," in nd
    one = namelist.downscaled_input(c, place(c).domains[1], gl.domains[-1], CYCLE, 34, 4)
    assert "bl_mynn_edmf                 = 0," in one


def test_experiments_configure_schedule_and_never_touch_the_nightly_folders(cfg):
    from nevis_forecast.wrf import experiments as wx
    spec = wx.load()
    names = list(spec["experiments"])
    assert len(names) >= 4 and spec["lead_hours"] == 24
    a = wx.configure(cfg, spec, names[0])
    assert a.run.lead_hours == 24 and a.work_dir.endswith(names[0]) and a.work_dir != cfg.work_dir
    assert a.namelist["physics"]["bl_mynn_edmf"] == [1, 1, 0] and cfg.namelist == {}
    d = wx.configure(cfg, spec, "D_more_levels")
    assert d.run.e_vert == 60 and cfg.run.e_vert == 45
    spec = {**spec, "work_dir": str(Path(cfg.work_dir).parent / "experiments")}
    assert wx.next_pending(cfg, spec) == (names[0], spec["cycles"][0])
    t = lambda h, m=0: datetime(2026, 12, 5, h, m, tzinfo=UTC)
    assert wx.can_start(t(14, 30), spec) and wx.can_start(t(23, 0), spec)
    assert not wx.can_start(t(23, 30), spec)            # 4.5 h would end after 03:30
    assert not wx.can_start(t(8), spec)                 # the nightly run's hours
    assert not wx.can_start(t(22, 30), spec, "D_more_levels")   # 5.8 h
    assert wx.model_name("B_gf_3km", "wrf_1km_gp") == "exp:B_gf_3km:wrf_1km_gp"
    h = wx.configure(cfg, spec, "H_gf_plus_aerosol")          # B and C together
    assert h.namelist["physics"] == {"cu_physics": [3, 3, 0], "mp_physics": [28, 28, 28]}
    assert h.wps_namelist["metgrid"]["constants_name"].endswith("QNWFA_QNIFA_SIGMA_MONTHLY.dat")
    # The parent test: H's physics exactly, only the parent differs.
    i = wx.configure(cfg, spec, "I_arpege_parent")
    assert i.parent == "arpege" and cfg.parent != "arpege"
    assert i.namelist == h.namelist and i.wps_namelist == h.wps_namelist
    w = namelist.wps(i, place(i), CYCLE, "/work/static/x")
    assert "'ARP', 'GFS'" in w and "constants_name" in w and "opt_metgrid_tbl_path         = './'" in w
    c, j = wx.configure(cfg, spec, "C_thompson_aerosol"), wx.configure(cfg, spec, "J_arpege_aerosol")
    assert j.parent == "arpege" and j.namelist == c.namelist and j.wps_namelist == c.wps_namelist
    # Side tests on other nights: their own cycles, queued after the screen's.
    assert wx.cycles(spec, "J_wet_nights") == ["2026120400", "2026120500", "2026120600"]
    assert wx.cycles(spec, "H_gf_plus_aerosol") == spec["cycles"]
    assert wx.side_cycles(spec) == {"2026120400", "2026120500", "2026120600"}
    assert wx.configure(cfg, spec, "H_wet_nights").namelist == h.namelist
    assert wx.configure(cfg, spec, "J_wet_nights").namelist == c.namelist
    rows = {(r["name"], r["cycle"]) for r in wx.table(cfg, spec)}
    assert ("J_wet_nights", "2026120500") in rows and ("J_wet_nights", "2026120100") not in rows


def test_experiment_settings_real_exe_refuses_are_caught_and_wps_extras_reach_metgrid(cfg):
    from nevis_forecast.wrf import experiments as wx
    spec = wx.load()
    with pytest.raises(ValueError, match="one cu_physics"):
        wx.check("x", {"namelist": {"physics": {"cu_physics": [1, 3, 0]}}})
    wx.check("x", {"namelist": {"physics": {"cu_physics": [3, 3, 0]}}})
    with pytest.raises(ValueError, match="mp_physics 28"):
        wx.check("x", {"namelist": {"physics": {"mp_physics": [28, 28, 28]}}})
    c = wx.configure(cfg, spec, "C_thompson_aerosol")
    w = namelist.wps(c, place(c), CYCLE, "/work/static/x")
    assert "constants_name               = '/geog/QNWFA_QNIFA_SIGMA_MONTHLY.dat'," in w
    assert "constants_name" not in namelist.wps(cfg, place(cfg), CYCLE, "/work/static/x") and cfg.wps_namelist == {}
    main = namelist.wrf_input(c, place(c), CYCLE, 34, 4)
    assert "wif_input_opt                = 1," in main and "mp_physics                   = 28, 28, 28," in main
    # The Guadeloupe downscale makes its own initial state: same metgrid and real.exe settings.
    g = c.downscale_layout_config(c.downscale[0])
    assert "constants_name" in namelist.wps(g, place(g), CYCLE, "/work/static/y")
    assert "wif_input_opt                = 1," in namelist.wrf_input(g, place(g), CYCLE, 34, 4)


def test_gfs_files_are_archived_and_old_cycles_dropped(tmp_path):
    root = tmp_path / "arch"
    (root / "2026070100").mkdir(parents=True)
    f = tmp_path / "gfs.t00z.pgrb2.0p25.f000"
    f.write_bytes(b"GRIB" + b"x" * 100 + b"7777")
    runner.archive_gfs([f], root / "2026120100", root, 120, datetime(2026, 12, 4, tzinfo=UTC))
    assert (root / "2026120100" / f.name).read_bytes() == f.read_bytes()
    assert not (root / "2026070100").exists()


def test_a_killed_experiment_is_run_again(cfg):
    import json as _json
    import os
    from nevis_forecast.wrf import experiments as wx
    spec = {**wx.load(), "work_dir": str(Path(cfg.work_dir).parent / "experiments")}
    name, cyc = next(iter(spec["experiments"])), spec["cycles"][0]
    c = wx.configure(cfg, spec, name)
    run = Path(c.work_dir).expanduser() / "runs" / cyc
    run.mkdir(parents=True)
    (run / "run_log.json").write_text(_json.dumps({"status": "running"}))
    assert wx.status(c, cyc) == "running"                      # just written: alive
    old = datetime.now(UTC).timestamp() - 3600
    os.utime(run / "run_log.json", (old, old))
    assert wx.status(c, cyc) == "stalled" and wx.next_pending(cfg, spec) == (name, cyc)
    ds = run / "ds_guadeloupe-1km"
    ds.mkdir()
    (ds / "rsl.error.0000").write_text("still going")
    assert wx.status(c, cyc) == "running"                      # the downscale is writing


# --- pausing for a game (scripts/wrf-watch.ps1, scripts/wrf-pause.sh) --------

def test_paused_time_counts_once_and_includes_a_pause_still_on(wrf_home):
    from nevis_forecast.wrf import pause
    (wrf_home / "logs").mkdir(parents=True)
    pause.log_path().write_text("100\t200\n150\t250\n900\t950\n")
    assert pause.paused_seconds(0, 1000) == 200           # 100–250 merged, plus 900–950
    assert pause.paused_seconds(220, 920) == 50           # only what falls in the step
    pause.flag_path().write_text("1000 5000")
    assert pause.paused_seconds(0, 1300, now=1300) == 500  # the open pause up to now
    assert pause.active(now=1300) and not pause.expired(now=1300)


def test_a_pause_nobody_refreshes_is_lifted_and_logged(wrf_home, monkeypatch):
    from nevis_forecast.wrf import pause
    calls = []
    monkeypatch.setattr(pause.subprocess, "run", lambda argv, **kw: calls.append(argv) or
                        type("R", (), {"stdout": "abc\n"})())
    wrf_home.mkdir()
    pause.flag_path().write_text("100 200")                # ran out long ago
    assert pause.wait_while_paused(sleep=lambda s: pytest.fail("should not wait")) == 0
    assert not pause.flag_path().exists() and ["docker", "unpause", "abc"] in calls
    assert pause.log_path().read_text() == "100\t200\n"


def test_a_step_waits_while_paused(wrf_home):
    import time as _t
    from nevis_forecast.wrf import pause
    wrf_home.mkdir()
    pause.flag_path().write_text(f"{_t.time():.0f} {_t.time() + 3600:.0f}")
    slept = []

    def sleep(s):
        slept.append(s)
        if len(slept) == 3:
            pause.flag_path().unlink()                     # the game ends
    assert pause.wait_while_paused(poll_s=10, sleep=sleep) == 30


def test_a_game_never_holds_the_nightly_forecast(cfg, wrf_home, monkeypatch):
    """Only experiments are paused: the nightly run must be stored before the
    12 UTC day-ahead issue time, so a pause flag neither holds its steps nor
    counts as paused time."""
    import dataclasses
    import time as _t
    from nevis_forecast.wrf import pause
    wrf_home.mkdir()
    pause.flag_path().write_text(f"{_t.time() - 600:.0f} {_t.time() + 3600:.0f}")
    local = cfg.model_copy(update={"executor": "local"}) if hasattr(cfg, "model_copy") else \
        dataclasses.replace(cfg, executor="local")
    monkeypatch.setattr(pause, "wait_while_paused",
                        lambda **kw: pytest.fail("the nightly run waited for a pause"))
    r = runner.Runner(local, CYCLE, job="nightly")
    r.run_dir.mkdir(parents=True)
    r.exec("true", r.run_dir)                               # runs at once
    # An experiment still waits.
    waited = []
    monkeypatch.setattr(pause, "wait_while_paused", lambda **kw: waited.append(1) or 0.0)
    runner.Runner(local, CYCLE, job="experiment").exec("true", r.run_dir)
    assert waited == [1]


def test_the_pause_script_freezes_experiments_only(tmp_path):
    import os
    import subprocess
    import time as _t
    script = Path(__file__).resolve().parents[1] / "scripts" / "wrf-pause.sh"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "docker.calls"
    (bindir / "docker").write_text(f'#!/bin/bash\necho "$*" >> {calls}\n[ "$1" = ps ] && echo abc\nexit 0\n')
    (bindir / "docker").chmod(0o755)
    home = tmp_path / "wrf"
    env = {**os.environ, "NEVIS_WRF_HOME": str(home), "PATH": f"{bindir}:{os.environ['PATH']}"}
    run = lambda *a: subprocess.run(["bash", str(script), *a], env=env, capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()
    run("pause", "900")
    ps = [c for c in calls.read_text().splitlines() if c.startswith("ps")]
    assert ps and all("label=nevis.job=experiment" in c for c in ps)
    # The nightly run holds the lock while a pause flag is set: not paused.
    (home / "logs" / ".lock-holder").write_text("nightly\n")
    holder = subprocess.Popen(["flock", str(home / "logs" / ".lock"), "sleep", "5"])
    try:
        for _ in range(50):
            if run("status").split()[0] == "nightly":
                break
            _t.sleep(0.1)
        assert run("status") == "nightly running 0"
    finally:
        holder.kill()


def test_containers_are_labelled_and_niced(cfg):
    r = runner.Runner(cfg, CYCLE, dry_run=True, job="experiment")
    r.exec("true", r.run_dir)
    assert "--label nevis.job=experiment" in r.commands[0]
    assert f"nevis-wrf:4.6 nice -n {cfg.run.nice} bash -lc true" in r.commands[0]


def test_paused_time_is_not_compute_time(cfg):
    r = runner.Runner(cfg, CYCLE, dry_run=True)
    rec = {"status": "ok", "steps": [{"step": "wrf", "seconds": 30000, "paused_seconds": 10000},
                                     {"step": "downscale", "seconds": 9000}]}
    v = r.verdict(rec)
    assert v["compute_seconds"] == 20000 and v["within_limit"]


def test_a_paused_experiment_is_not_stalled_and_a_stopped_one_runs_again(cfg, wrf_home):
    import json as _json
    import os
    import time as _t
    from nevis_forecast.wrf import experiments as wx, pause
    spec = {**wx.load(), "work_dir": str(Path(cfg.work_dir).parent / "experiments")}
    name, cyc = next(iter(spec["experiments"])), spec["cycles"][0]
    c = wx.configure(cfg, spec, name)
    run = Path(c.work_dir).expanduser() / "runs" / cyc
    run.mkdir(parents=True)
    (run / "run_log.json").write_text(_json.dumps({"status": "running"}))
    old = _t.time() - 3600
    os.utime(run / "run_log.json", (old, old))
    wrf_home.mkdir()
    pause.flag_path().write_text(f"{old:.0f} {_t.time() + 900:.0f}")
    assert wx.status(c, cyc) == "paused"                    # silent because frozen, not killed
    assert wx.next_pending(cfg, spec) != (name, cyc)
    pause.flag_path().unlink()
    (run / "run_log.json").write_text(_json.dumps({"status": "interrupted"}))
    assert wx.status(c, cyc) == "interrupted" and wx.next_pending(cfg, spec) == (name, cyc)


def test_an_experiment_stopped_for_the_nightly_run_starts_no_new_step(cfg, wrf_home):
    r = runner.Runner(cfg, CYCLE, job="experiment")
    r.run_dir.mkdir(parents=True)
    wrf_home.mkdir()
    from nevis_forecast.wrf import pause
    pause.interrupt_path().touch()
    with pytest.raises(RuntimeError, match="nightly"):
        r.exec("true", r.run_dir)
    assert not runner.Runner(cfg, CYCLE, job="nightly")._interrupted()


def test_no_experiment_starts_in_the_half_hour_before_the_nightly_run():
    """It used to: past the deadline it rolled on to tomorrow's, so a run
    could start minutes before the nightly and hold the PC through its start."""
    from nevis_forecast.wrf import experiments as wx
    spec = {"finish_by_utc": "03:30", "expected_hours": 4.5, "experiments": {"x": {"hours": 0.1}}}
    t = lambda d, h, m=0: datetime(2026, 12, d, h, m, tzinfo=UTC)  # noqa: E731
    for hm in ((3, 31), (3, 50), (3, 59), (4, 0), (4, 14)):
        assert not wx.can_start(t(5, *hm), spec, "x"), hm
    assert wx.can_start(t(5, 3, 15), spec, "x")            # 6 min of work, done by 03:30
    assert wx.next_nightly(t(5, 3, 50), spec) == t(5, 4, 0)
    assert wx.next_nightly(t(5, 14, 15), spec) == t(6, 4, 0)
    assert wx.stop_at(t(5, 14, 15), spec) == t(6, 3, 55)
    real = wx.load()                                       # the live file agrees with the task's start
    assert (real["finish_by_utc"], real["nightly_utc"]) == ("03:30", "04:00")
    assert "$AtUtc = '04:00'" in (ROOT / "scripts" / "register-wrf-task.ps1").read_text(encoding="utf-8")


def test_an_experiment_out_of_time_stops_itself_for_the_nightly_run(cfg, wrf_home, monkeypatch):
    """Even frozen by a game: it must not be holding the PC when the nightly starts."""
    from nevis_forecast.wrf import pause
    wrf_home.mkdir()
    calls = []
    monkeypatch.setattr(pause.subprocess, "run", lambda argv, **kw: calls.append(argv) or
                        type("R", (), {"stdout": "abc\n"})())
    now = [datetime(2026, 12, 6, 4, 0, tzinfo=UTC)]
    stop = datetime(2026, 12, 6, 4, 10, tzinfo=UTC)
    local = cfg.model_copy(update={"executor": "local"})
    r = runner.Runner(local, CYCLE, job="experiment", clock=lambda: now[0], stop_at=stop)
    r.run_dir.mkdir(parents=True)
    r.exec("true", r.run_dir)                              # still in time
    assert calls == []
    now[0] = stop
    with pytest.raises(RuntimeError, match="nightly"):
        r.exec("true", r.run_dir)
    assert ["docker", "stop", "-t", "30", "abc"] in calls and r._interrupted()
    # A game's pause does not hold it past its time either.
    import time as _t
    pause.flag_path().write_text(f"{_t.time():.0f} {_t.time() + 3600:.0f}")
    r2 = runner.Runner(local, CYCLE, job="experiment", clock=lambda: now[0], stop_at=stop)
    with pytest.raises(RuntimeError, match="nightly"):
        r2.exec("true", r.run_dir)
    # The nightly run has no stop time.
    assert runner.Runner(local, CYCLE, job="nightly", stop_at=stop).stop_at is None


def _wrfinput(path, smois, isltyp, land):
    with h5py.File(path, "w") as f:
        f["SMOIS"] = np.full((1, 4, *land.shape), smois, dtype="float32")
        f["SH2O"] = np.full((1, 4, *land.shape), smois, dtype="float32")
        f["ISLTYP"] = isltyp[None].astype("int32")
        f["LANDMASK"] = land[None].astype("float32")


def test_wet_soil_sets_each_land_cell_to_its_soil_types_field_capacity(tmp_path):
    from nevis_forecast.wrf import soil
    land = np.array([[1, 1, 0], [1, 1, 0]])
    isltyp = np.array([[12, 6, 14], [9, 14, 14]])     # clay, loam, water; clay loam, water on land (kept)
    _wrfinput(tmp_path / "wrfinput_d03", 0.242, isltyp, land)
    (r,) = soil.apply(tmp_path, [3], 1.0)
    with h5py.File(tmp_path / "wrfinput_d03") as f:
        sm, sh = f["SMOIS"][()], f["SH2O"][()]
    assert np.allclose(sm[0, :, 0, 0], 0.412) and np.allclose(sm[0, :, 0, 1], 0.329) and np.allclose(sm[0, :, 1, 0], 0.382)
    assert np.allclose(sm[0, :, :, 2], 0.242) and np.allclose(sm[0, :, 1, 1], 0.242)   # sea and water type untouched
    assert np.array_equal(sm, sh) and r["land_points"] == 3 and r["before"]["mean"] == 0.242
    assert (tmp_path / "soil.json").is_file()
    # Half way from the wilting point: clay 0.138 + 0.5 × (0.412 − 0.138).
    assert np.isclose(soil.target(np.array([12]), 0.5)[0], 0.275)


def test_wet_soil_experiment_reaches_the_runner_and_the_nightly_keeps_gfs_soil(cfg):
    from nevis_forecast.wrf import experiments as wx
    g = wx.configure(cfg, wx.load(), "G_wet_soil")
    assert g.soil.moisture == "fraction" and g.soil.domains == [2, 3] and cfg.soil.moisture == "parent"
    r = runner.Runner(g, CYCLE, dry_run=True)
    r.run(*ISLAND)
    assert any(c.startswith("soil moisture 1.0 of field capacity -> wrfinput_d02, wrfinput_d03") for c in r.commands)
    n = runner.Runner(cfg, CYCLE, dry_run=True)
    n.run(*ISLAND)
    assert not any(c.startswith("soil moisture") for c in n.commands)
    with pytest.raises(ValueError, match="soil.domains"):
        wcfg.WrfConfig.model_validate({**cfg.model_dump(), "soil": {"domains": [4]}})


SCREEN = {"rows": [   # /api/onekm "screen" as of 9 Dec 2026 (1–2 Dec, 36 h on Guadeloupe)
    {"name": "control", "cycles": ["2026-12-01", "2026-12-02"],
     "wrf_1km_gp": {"hours": 36, "rain_ratio": 0.54, "fss_11": 0.155, "fss_21": 0.182},
     "nevis_gauges": {"model_mm": 20.39}},
    {"name": "A_edmf_off_1km", "cycles": ["2026-12-01", "2026-12-02"],
     "wrf_1km_gp": {"hours": 36, "rain_ratio": 0.56, "fss_11": 0.169, "fss_21": 0.197},
     "nevis_gauges": {"model_mm": 20.06}},
    {"name": "B_gf_3km", "cycles": ["2026-12-01", "2026-12-02"],
     "wrf_1km_gp": {"hours": 36, "rain_ratio": 0.98, "fss_11": 0.186, "fss_21": 0.232},
     "nevis_gauges": {"model_mm": 18.61}},
    {"name": "C_thompson_aerosol", "cycles": ["2026-12-01", "2026-12-02"],
     "wrf_1km_gp": {"hours": 36, "rain_ratio": 0.72, "fss_11": 0.209, "fss_21": 0.246},
     "nevis_gauges": {"model_mm": 14.93}},
    {"name": "D_more_levels", "cycles": ["2026-12-01", "2026-12-02"],
     "wrf_1km_gp": {"hours": 36, "rain_ratio": 0.59, "fss_11": 0.163, "fss_21": 0.195},
     "nevis_gauges": {"model_mm": 16.65}},
    {"name": "H_gf_plus_aerosol", "cycles": ["2026-12-01"],
     "wrf_1km_gp": {"hours": 18, "rain_ratio": 1.1, "fss_11": 0.3, "fss_21": 0.35},
     "nevis_gauges": {"model_mm": 9.0}},
]}


def test_the_best_qualifying_experiment_is_promoted_and_the_rest_say_why(cfg):
    from nevis_forecast.wrf import experiments as wx, promote

    spec = wx.load()
    pick = promote.choose(SCREEN, spec, cfg.promote)
    # C has the best skill but only 73 % of the nightly's rain at the Nevis gauges (80 % asked): B.
    assert pick["name"] == "B_gf_3km" and abs(pick["control_skill"] - 0.1685) < 1e-3
    why = pick["why"]
    assert "not 0.02 above" in why["A_edmf_off_1km"] and "Nevis gauges" in why["C_thompson_aerosol"]
    assert "costs 5.8 h" in why["D_more_levels"] and "every screen night" in why["H_gf_plus_aerosol"]
    assert "every screen night" in why["E_fine_terrain"]
    assert "side test" in why["J_wet_nights"] and "side test" in why["H_wet_nights"]
    loose = cfg.promote.model_copy(update={"min_gauge_share": 0.5})
    assert promote.choose(SCREEN, spec, loose)["name"] == "C_thompson_aerosol"
    # Failed once: never again; B is next. Too wet: not picked.
    assert promote.choose(SCREEN, spec, loose, {"C_thompson_aerosol"})["name"] == "B_gf_3km"
    p = promote.choose(SCREEN, spec, cfg.promote.model_copy(update={"rain_ratio_max": 0.9}))
    assert p["name"] is None and "outside" in p["why"]["B_gf_3km"]
    assert promote.choose(None, spec, cfg.promote)["name"] is None


def test_promotion_is_saved_logged_and_survives_the_site_being_down(cfg, tmp_path):
    from nevis_forecast.wrf import experiments as wx, promote

    c = cfg.model_copy(update={"work_dir": str(tmp_path), "promote": cfg.promote.model_copy(update={"pin": None})})
    spec = wx.load()

    class R:
        def raise_for_status(self): pass
        def json(self): return {"screen": SCREEN}

    def down(*a, **k):
        raise httpx.ConnectError("no route")

    night, name = promote.nightly_config(c, spec, get=lambda *a, **k: R())
    assert name == "B_gf_3km" and night.namelist["physics"]["cu_physics"] == [3, 3, 0]
    assert night.work_dir == c.work_dir and night.run.lead_hours == c.run.lead_hours     # still the nightly's
    hist = (tmp_path / promote.HISTORY).read_text()
    assert hist.count("\n") == 1 and "config/wrf.yaml -> B_gf_3km" in hist
    assert promote.nightly_config(c, spec, get=down)[1] == "B_gf_3km"                     # saved choice stands
    assert (tmp_path / promote.HISTORY).read_text() == hist                              # no change, no line
    promote.mark_failed(c, "B_gf_3km")
    assert promote.nightly_config(c, spec, get=down)[1] is None
    assert promote.nightly_config(c, spec, get=lambda *a, **k: R())[1] is None           # nothing else qualifies
    assert promote.nightly_config(c.model_copy(update={"promote": c.promote.model_copy(update={"enabled": False})}),
                                  spec, get=lambda *a, **k: R()) == (c.model_copy(update={"promote": c.promote.model_copy(update={"enabled": False})}), None)


def test_the_nightly_is_pinned_on_c_whatever_the_scores_say(cfg, tmp_path):
    from nevis_forecast.wrf import experiments as wx, promote

    c = cfg.model_copy(update={"work_dir": str(tmp_path)})
    spec = wx.load()
    assert c.promote.pin == "C_thompson_aerosol"
    wx.check(c.promote.pin, spec["experiments"][c.promote.pin])

    def never(*a, **k):
        raise AssertionError("a pinned run doesn't read the scores")

    night, name = promote.nightly_config(c, spec, get=never)
    i, w = namelist.wrf_input(night, place(night), CYCLE, 34, 4), namelist.wps(night, place(night), CYCLE, "/work/static/x")
    assert name == "C_thompson_aerosol"
    assert "mp_physics                   = 28, 28, 28," in i and "cu_physics                   = 1, 0, 0," in i
    assert "wif_input_opt                = 1," in i and "QNWFA_QNIFA_SIGMA_MONTHLY.dat" in w
    assert "run_hours                    = 54," in i and night.work_dir == c.work_dir
    # The experiments and the fallback still start from the old setup.
    assert c.physics.mp_physics == 8 and c.namelist == {}
    # A failed night is logged, and the next one tries C again.
    promote.mark_failed(c, name)
    assert promote._read(tmp_path / promote.STATE)["failed"] == []
    assert "failed a nightly run" in (tmp_path / promote.HISTORY).read_text()
    assert promote.nightly_config(c, spec, get=never)[1] == name
    typo = c.model_copy(update={"promote": c.promote.model_copy(update={"pin": "C_typo"})})
    with pytest.raises(ValueError, match="no such experiment"):
        promote.nightly_config(typo, spec, get=never)


def test_finer_terrain_gets_its_own_static_fields_and_the_nightly_keeps_its_old_ones(cfg):
    from nevis_forecast.wrf import experiments as wx

    e = wx.adopt(cfg, wx.load(), "E_fine_terrain")
    assert runner.layout_id(e) != runner.layout_id(cfg)
    assert runner.layout_id(cfg.model_copy(update={"wps_namelist": {"metgrid": {"constants_name": "x"}}})) \
        == runner.layout_id(cfg)


def test_wet_soil_also_writes_netcdf3_wrfinput_whose_soil_is_on_the_time_record(tmp_path):
    """WRF's own wrfinput on the PC is netCDF classic: SMOIS on the Time
    record dimension, which `...` can't index (G_wet_soil failed so, 9 Dec)."""
    from scipy.io import netcdf_file

    from nevis_forecast.wrf import soil
    land = np.array([[1, 0]])
    with netcdf_file(tmp_path / "wrfinput_d02", "w") as f:
        f.createDimension("Time", None)
        f.createDimension("soil_layers_stag", 4)
        f.createDimension("south_north", 1)
        f.createDimension("west_east", 2)
        for n in ("SMOIS", "SH2O"):
            v = f.createVariable(n, "f", ("Time", "soil_layers_stag", "south_north", "west_east"))
            v[:] = np.full((1, 4, 1, 2), 0.242, dtype="float32")
        f.createVariable("ISLTYP", "i", ("Time", "south_north", "west_east"))[:] = np.array([[[12, 14]]])
        f.createVariable("LANDMASK", "f", ("Time", "south_north", "west_east"))[:] = land[None]
    (r,) = soil.apply(tmp_path, [2], 1.0)
    with netcdf_file(tmp_path / "wrfinput_d02", mmap=False) as f:
        sm = np.array(f.variables["SMOIS"].data)
    assert sm.shape == (1, 4, 1, 2) and np.allclose(sm[0, :, 0, 0], 0.412) and np.allclose(sm[0, :, 0, 1], 0.242)
    assert r["land_points"] == 1


def test_the_experiments_file_is_found_in_the_image_layout(tmp_path, monkeypatch):
    """Installed under site-packages (the image), the repo's config/ is not
    beside the package: NEVIS_CONFIG's folder (/app/config) is used."""
    from nevis_forecast.wrf import experiments as wx

    real = wx.default_path().read_text(encoding="utf-8")
    (tmp_path / "wrf_experiments.yaml").write_text(real, encoding="utf-8")
    monkeypatch.setenv("NEVIS_CONFIG", str(tmp_path / "settings.yaml"))
    monkeypatch.setattr(wx, "__file__", str(tmp_path / "venv" / "site-packages" / "nevis_forecast" / "wrf" / "experiments.py"))
    assert wx.default_path() == tmp_path / "wrf_experiments.yaml"
    assert wx.side_cycles(wx.load()) == {"2026120400", "2026120500", "2026120600"}


def test_a_side_test_too_wet_on_its_own_nights_blocks_the_same_physics(cfg):
    from nevis_forecast.wrf import experiments as wx, promote

    spec = wx.load()
    rows = [dict(r) for r in SCREEN["rows"] if r["name"] != "H_gf_plus_aerosol"]
    rows.append({"name": "H_gf_plus_aerosol", "cycles": ["2026-12-01", "2026-12-02"],
                 "wrf_1km_gp": {"hours": 36, "rain_ratio": 1.33, "fss_11": 0.23, "fss_21": 0.277},
                 "nevis_gauges": {"model_mm": 21.0}})
    screen = {"rows": rows}
    assert promote.choose(screen, spec, cfg.promote)["name"] == "H_gf_plus_aerosol"
    # As scored 15 Dec: H's physics made 2.9x the radar on wet 4-6 Dec.
    wet = {"name": "H_wet_nights", "cycles": ["2026-12-04", "2026-12-05", "2026-12-06"],
           "wrf_1km_gp": {"hours": 54, "rain_ratio": 2.89, "fss_11": 0.258, "fss_21": 0.324}}
    pick = promote.choose({"rows": rows + [wet]}, spec, cfg.promote)
    assert pick["name"] == "B_gf_3km"
    assert "H_wet_nights's nights" in pick["why"]["H_gf_plus_aerosol"]
