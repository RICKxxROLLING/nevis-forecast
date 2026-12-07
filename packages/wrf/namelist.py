"""namelist.wps and namelist.input from the config and the placed domains.

Paths inside the namelists are container paths: the work dir is mounted at
/work and the static geography at /geog (runner.py). The metgrid level
counts are read from the met_em files rather than guessed, so a GFS change
in vertical levels cannot silently break real.exe.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

from .config import WrfConfig
from .domain import Layout, Placed

GEOG_MOUNT = "/geog"
WPS_HOME = "/opt/WPS"


def _fmt(v) -> str:
    if isinstance(v, bool):
        return ".true." if v else ".false."
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def render(groups: dict[str, dict]) -> str:
    """Fortran namelist text. A list becomes one comma-separated entry per
    domain, the way WRF expects."""
    lines = []
    for g, items in groups.items():
        lines.append(f"&{g}")
        for k, v in items.items():
            vals = v if isinstance(v, (list, tuple)) else [v]
            lines.append(f" {k:<28} = {', '.join(_fmt(x) for x in vals)},")
        lines.append("/")
        lines.append("")
    return "\n".join(lines)


def wrf_date(t: datetime) -> str:
    return t.strftime("%Y-%m-%d_%H:%M:%S")


def sources(cfg: WrfConfig) -> list[str]:
    """ungrib output prefixes, in metgrid's fg_name order. GFS alone: FILE.
    ARPEGE: its atmosphere (ARP) and GFS's soil (GFS), two ungrib passes
    with tables that share no field (vtables.py)."""
    return ["ARP", "GFS"] if cfg.parent == "arpege" else ["FILE"]


def wps(cfg: WrfConfig, layout: Layout, cycle: datetime, static_dir: str, prefix: str | None = None) -> str:
    """`static_dir` is the container path where geogrid's geo_em files live
    (made once per domain layout, reused by every cycle's metgrid).
    `prefix`: ungrib's output prefix for this pass (default: the first
    source)."""
    n = len(layout.domains)
    end = cycle + timedelta(hours=cfg.run.lead_hours)
    d = layout.domains
    p = layout.projection
    groups = {
        "share": {
            "wrf_core": "ARW", "max_dom": n,
            "start_date": [wrf_date(cycle)] * n,
            # Nests only need their first time from metgrid (real.exe makes
            # the boundaries from the outer domain alone).
            "end_date": [wrf_date(end)] + [wrf_date(cycle)] * (n - 1),
            "interval_seconds": cfg.gfs.interval_hours * 3600,
            "opt_output_from_geogrid_path": static_dir.rstrip("/") + "/",
        },
        "geogrid": {
            "opt_geogrid_tbl_path": f"{WPS_HOME}/geogrid/",
            "parent_id": [x.parent for x in d],
            "parent_grid_ratio": [x.ratio for x in d],
            "i_parent_start": [x.i_parent_start for x in d],
            "j_parent_start": [x.j_parent_start for x in d],
            "e_we": [x.spec.e_we for x in d],
            "e_sn": [x.spec.e_sn for x in d],
            "geog_data_res": ["default"] * n,
            "dx": d[0].spec.dx_km * 1000, "dy": d[0].spec.dx_km * 1000,
            "map_proj": "mercator",
            "ref_lat": round(p.ref_lat, 4), "ref_lon": round(p.ref_lon, 4),
            "truelat1": round(p.ref_lat, 4), "stand_lon": round(p.ref_lon, 4),
            "geog_data_path": GEOG_MOUNT,
        },
        "ungrib": {"out_format": "WPS", "prefix": prefix or sources(cfg)[0]},
        # ARPEGE: the runner's own METGRID.TBL in the run folder (vtables.METGRID_TBL_CMD).
        "metgrid": {"fg_name": sources(cfg), "io_form_metgrid": 2,
                    "opt_metgrid_tbl_path": "./" if cfg.parent == "arpege" else f"{WPS_HOME}/metgrid/"},
    }
    for g, items in cfg.wps_namelist.items():
        groups.setdefault(g, {}).update(items)
    return render(groups)


def wrf_input(cfg: WrfConfig, layout: Layout, cycle: datetime, metgrid_levels: int, soil_levels: int,
              domains: list[Placed] | None = None, interval_seconds: int | None = None,
              time_control_extra: dict | None = None) -> str:
    """namelist.input for `layout` (real.exe and wrf.exe), or for `domains`
    given explicitly (ndown and the downscaled run, where the grids are
    renumbered). `interval_seconds` defaults to the GFS interval."""
    d = domains if domains is not None else layout.domains
    n = len(d)
    end = cycle + timedelta(hours=cfg.run.lead_hours)
    ph = cfg.physics
    per = lambda v: [v] * n
    interval = interval_seconds or cfg.gfs.interval_hours * 3600
    groups = _wrf_groups(cfg, d, n, cycle, end, ph, per, interval, metgrid_levels, soil_levels)
    if time_control_extra:
        groups["time_control"].update(time_control_extra)
    apply_overrides(groups, cfg, d)
    return render(groups)


def apply_overrides(groups: dict, cfg: WrfConfig, d: list[Placed]) -> None:
    """cfg.namelist on top of the generated namelist (physics experiments).
    Per-domain lists are matched to the rendered grids by grid spacing."""
    main_dx = [x.dx_km for x in cfg.domains]
    for g, items in cfg.namelist.items():
        grp = groups.setdefault(g, {})
        for k, v in items.items():
            if isinstance(v, (list, tuple)):
                vals = []
                for x in d:
                    i = next((j for j, dx in enumerate(main_dx) if abs(dx - x.spec.dx_km) < 1e-9), len(v) - 1)
                    vals.append(v[min(i, len(v) - 1)])
                grp[k] = vals
            else:
                grp[k] = v


def renumber(domains: list[Placed]) -> list[Placed]:
    """The same grids as a stand-alone set: the first becomes d01 (no parent),
    each later one keeps its own ratio and parent start, renumbered."""
    out = []
    for k, x in enumerate(domains, start=1):
        if k == 1:
            out.append(replace(x, index=1, parent=1, ratio=1, i_parent_start=1, j_parent_start=1))
        else:
            out.append(replace(x, index=k, parent=k - 1))
    return out


def ndown_input(cfg: WrfConfig, parent: Placed, child: Placed, cycle: datetime, metgrid_levels: int,
                soil_levels: int) -> str:
    """ndown.exe: the parent's hourly output as d01, the downscale grid as
    d02 (its parent start as placed under that parent)."""
    return wrf_input(cfg, None, cycle, metgrid_levels, soil_levels, domains=renumber([parent, child]),
                     interval_seconds=parent.spec.history_minutes * 60,
                     time_control_extra={"io_form_auxinput2": 2})


def downscaled_input(cfg: WrfConfig, parent: Placed, child: Placed, cycle: datetime, metgrid_levels: int,
                     soil_levels: int) -> str:
    """wrf.exe for the downscale grid alone, on ndown's initial and boundary files."""
    return wrf_input(cfg, None, cycle, metgrid_levels, soil_levels, domains=renumber([child]),
                     interval_seconds=parent.spec.history_minutes * 60)


def _wrf_groups(cfg, d, n, cycle, end, ph, per, interval, metgrid_levels, soil_levels) -> dict:
    return ({
        "time_control": {
            "run_days": 0, "run_hours": cfg.run.lead_hours, "run_minutes": 0, "run_seconds": 0,
            "start_year": per(cycle.year), "start_month": per(cycle.month), "start_day": per(cycle.day),
            "start_hour": per(cycle.hour),
            "end_year": per(end.year), "end_month": per(end.month), "end_day": per(end.day), "end_hour": per(end.hour),
            "interval_seconds": interval,
            "input_from_file": per(True),
            "history_interval": [x.spec.history_minutes for x in d],
            "frames_per_outfile": per(1),
            "restart": False, "restart_interval": 100000,
            "io_form_history": 2, "io_form_restart": 2, "io_form_input": 2, "io_form_boundary": 2,
            "history_outname": "wrfout_d<domain>_<date>",
            # Colons stay in file names (everything lives in WSL's Linux file
            # system): with nocolons on, real.exe looks for met_em files
            # without colons, which metgrid never writes.
            "nocolons": False,
        },
        "domains": {
            "time_step": int(d[0].time_step_s),
            "max_dom": n,
            "e_we": [x.spec.e_we for x in d], "e_sn": [x.spec.e_sn for x in d],
            "e_vert": per(cfg.run.e_vert),
            "p_top_requested": cfg.run.p_top_pa,
            "num_metgrid_levels": metgrid_levels,
            "num_metgrid_soil_levels": soil_levels,
            "dx": [x.spec.dx_km * 1000 for x in d], "dy": [x.spec.dx_km * 1000 for x in d],
            "grid_id": [x.index for x in d],
            "parent_id": [0] + [x.parent for x in d[1:]],
            "i_parent_start": [x.i_parent_start for x in d],
            "j_parent_start": [x.j_parent_start for x in d],
            "parent_grid_ratio": [x.ratio for x in d],
            "parent_time_step_ratio": [x.ratio for x in d],
            # One-way nesting: each nest is scored on its own, and the 1 km
            # domain does not rewrite the 3 km one it is compared against.
            "feedback": 0,
            "smooth_option": 0,
        },
        "physics": {
            "mp_physics": per(ph.mp_physics),
            "ra_lw_physics": per(ph.ra_lw_physics), "ra_sw_physics": per(ph.ra_sw_physics),
            "radt": per(ph.radt_minutes),
            "sf_sfclay_physics": per(ph.sf_sfclay_physics),
            "sf_surface_physics": per(ph.sf_surface_physics),
            "bl_pbl_physics": per(ph.bl_pbl_physics), "bldt": per(0),
            "cu_physics": [ph.cu_physics if x.spec.cumulus else 0 for x in d], "cudt": per(5),
            "isfflx": 1, "ifsnow": 0, "icloud": 1,
            "surface_input_source": 3, "num_soil_layers": 4, "num_land_cat": 21,
            "sf_urban_physics": per(0), "sf_lake_physics": per(ph.sf_lake_physics),
        },
        "dynamics": {
            "hybrid_opt": 2, "w_damping": 1, "diff_opt": per(1), "km_opt": per(4),
            "diff_6th_opt": per(0), "diff_6th_factor": per(0.12),
            "base_temp": 290.0, "damp_opt": 3, "zdamp": per(5000.0), "dampcoef": per(0.2),
            "khdif": per(0), "kvdif": per(0), "non_hydrostatic": per(True),
            "moist_adv_opt": per(1), "scalar_adv_opt": per(1), "gwd_opt": 0, "epssm": per(0.1),
        },
        "bdy_control": {
            "spec_bdy_width": 5,
            "specified": [True] + [False] * (n - 1),
            "nested": [False] + [True] * (n - 1),
        },
        "namelist_quilt": {"nio_tasks_per_group": 0, "nio_groups": 1},
    })
