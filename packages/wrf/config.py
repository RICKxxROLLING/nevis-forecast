"""Settings for the WRF trial, in their own file (config/wrf.yaml).

Kept out of settings.yaml on purpose: the forecast service never runs WRF,
and a new top-level section there would make every host copy look stale.
The house position still comes from settings.yaml + NEVIS_LATITUDE /
NEVIS_LONGITUDE, never from this file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class Domain(BaseModel):
    """One WRF domain. The outermost has no parent; each nest is centred on
    its own `center` (lat, lon), placed inside its parent at a whole number of
    parent cells."""

    name: str
    dx_km: float = Field(gt=0)
    e_we: int = Field(gt=10)          # grid points west–east (staggered: cells + 1)
    e_sn: int = Field(gt=10)
    center: tuple[float, float]
    cumulus: bool = False             # cumulus scheme on (coarse domains only)
    history_minutes: int = 60


class Physics(BaseModel):
    """WRF option numbers. Defaults follow docs/PLAN.md §7: Thompson, MYNN,
    RRTMG, Noah; cumulus only on the 9 km parent (grey zone below that)."""

    mp_physics: int = 8               # Thompson
    bl_pbl_physics: int = 5           # MYNN 2.5
    sf_sfclay_physics: int = 5        # MYNN surface layer
    sf_surface_physics: int = 2       # Noah LSM
    ra_lw_physics: int = 4            # RRTMG
    ra_sw_physics: int = 4
    radt_minutes: int = 10
    cu_physics: int = 1               # Kain–Fritsch, where Domain.cumulus
    sf_lake_physics: int = 0


class Gfs(BaseModel):
    """GFS 0.25° boundary conditions from NOMADS, cut to a box around the
    outer domain by the grib filter (~6 MB a file instead of ~500 MB)."""

    filter_url: str = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
    # Fallback when NOMADS has rolled the cycle off (it keeps ~10 days):
    # whole files from the NOAA Open Data bucket, ~500 MB each.
    aws_url: str = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
    interval_hours: int = 3
    margin_deg: float = 3.0           # beyond the outer domain on each side
    timeout_s: float = 120
    retries: int = 3
    # Files fetched at once. NOAA allows 120 requests a minute per address
    # (NWS SCN 21-32); 19 files, 3 at a time, stay far below it.
    workers: int = Field(default=3, ge=1, le=6)
    # One NOMADS file normally takes ~20 s; some crawl for 8-25 min without
    # failing (20 and 22 Dec 2026). Past this it is dropped and asked again.
    file_limit_s: float = Field(default=90, gt=0)
    aws_limit_s: float = Field(default=900, gt=0)      # the whole ~500 MB file
    # The run starts at 04:00 UTC and the last file can appear a few minutes
    # later: ask again every poll_s, for up to wait_minutes, trying AWS too
    # once NOMADS has been without it for aws_after_s.
    poll_s: float = Field(default=20, gt=0)
    aws_after_s: float = Field(default=300, ge=0)
    wait_minutes: float = Field(default=60, ge=0)


class Arpege(BaseModel):
    """Météo-France ARPEGE 0.25° (global) as the parent in place of GFS's
    atmosphere: open data (Licence Ouverte 2.0), no key, in the public
    object store the AROME logger also reads. The store keeps about two
    weeks of runs, so a past night can be re-run only within that window
    (or from the archive below). Soil still comes from GFS: ARPEGE publishes
    only soil water on two layers, in Météo-France's own codes, and no deep
    soil temperature (docs/PHASE3-WRF.md, "Choosing the parent model")."""

    base_url: str = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
    # Pressure levels above this (lower pressure) are not fetched: the
    # model top is run.p_top_pa (50 hPa), and ARPEGE goes up to 1 hPa.
    min_pressure_pa: int = 5000
    workers: int = Field(default=8, ge=1)
    timeout_s: float = 120
    retries: int = 3
    # Each cycle's cut-down files (a few MB a time) are kept here, so past
    # nights can be re-run after the store has dropped them.
    archive_dir: str = "~/nevis-wrf/arpege-archive"
    archive_days: int = Field(default=120, ge=0)


class Run(BaseModel):
    cycle_hour: int = 0               # 00 UTC GFS
    lead_hours: int = 48
    # Kill criterion (PLAN §7): a cycle must finish in under half its lead.
    max_wall_fraction: float = 0.5
    mpi_ranks: int = 8                # one per physical core on the 3800X
    # Linux niceness of every step (0 = normal, 19 = lowest): other work in
    # WSL comes first. Games run on Windows, where the watcher lowers the WSL
    # VM's own priority and pauses the run (scripts/wrf-watch.ps1).
    nice: int = Field(default=10, ge=0, le=19)
    e_vert: int = 45
    p_top_pa: int = 5000
    time_step_per_km: float = 5.0     # outer time step = this × dx (s); < 6 is the usual safe range
    # Disk: after a good run only the 1 km output is kept (~2 GB), and old
    # run folders are removed so the work dir stays flat (~35 GB of setup
    # plus at most max_runs_gb of runs).
    keep_runs: int = Field(default=7, ge=1)
    max_runs_gb: float = Field(default=15, gt=0)
    # Each cycle's GFS boundary files (~60 MB, already cut to the domain) are
    # kept here, outside the run folders, so past nights can be re-run with
    # other settings after NOAA has rolled them off (~10 days).
    gfs_archive_dir: str = "~/nevis-wrf/gfs-archive"
    gfs_archive_days: int = Field(default=120, ge=0)


class MapView(BaseModel):
    """The area the page's 1 km model map shows: St Kitts, Nevis and the sea
    upwind, on a regular 0.01° grid (~1 km). Must lie inside the 1 km domain."""

    lat_min: float = 16.98
    lat_max: float = 17.42
    lon_min: float = -62.90
    lon_max: float = -62.38
    step_deg: float = 0.01


class Store(BaseModel):
    provider: str = "wrf-home"
    model: str = "wrf_1km"
    # Which domain's output is the forecast (the innermost).
    domain: str = "d03"
    map: MapView = Field(default_factory=MapView)
    variables: list[Literal["precipitation", "temperature_2m", "relative_humidity_2m",
                            "wind_speed_10m", "wind_direction_10m"]] = [
        "precipitation", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m"]


class Downscale(BaseModel):
    """A 1 km grid run after the main forecast is stored, from the main
    run's 3 km output (WRF's ndown: one-way, hourly boundaries). For
    verification and calibration only (Guadeloupe: tall terrain, close to
    the Le Moule radar), so it never delays the forecast."""

    domain: Domain
    parent: int = 2                   # which main domain feeds it (1-based; the 3 km)
    model: str
    map: MapView
    # The parent's own rain over the same map, stored under this name (None: not kept).
    parent_model: str | None = None
    enabled: bool = True


class Soil(BaseModel):
    """Initial soil moisture. "parent": as real.exe makes it from the parent
    (GFS), which has no land at St Kitts or Nevis and so gives both islands
    Antigua's one value. "fraction": each land cell set to its soil type's
    wilting point + fraction × (field capacity − wilting point) on every
    layer, after real.exe, on the listed domains (1-based; soil.py)."""

    moisture: Literal["parent", "fraction"] = "parent"
    fraction: float = Field(default=1.0, ge=0, le=1)
    domains: list[int] = [2, 3]


class Promote(BaseModel):
    """The nightly run takes the best physics experiment so far (promote.py).
    An experiment is promoted only when it has been scored on every screen
    night and clearly beats the nightly settings it was compared with."""

    enabled: bool = True
    # Always this experiment, whatever the scores say (None: choose by score).
    pin: str | None = None
    # The screen's scores, as the Nevis service publishes them.
    screen_url: str = "https://nevis.hireclan.org/api/onekm"
    # Guadeloupe 1 km against the radar (> 0.5 mm): the mean of the
    # fractions skill at 11 and 21 km must beat the nightly's by this much.
    min_gain: float = 0.02
    # Its total rain over the radar must land in this window.
    rain_ratio_min: float = 0.6
    rain_ratio_max: float = 1.5
    # At the Nevis gauges it may not drop below this share of the nightly's rain.
    min_gauge_share: float = 0.8
    # Nor cost much more PC time than the nightly (an experiment's `hours`
    # against the screen's expected_hours).
    max_cost_factor: float = 1.15


class WrfConfig(BaseModel):
    enabled: bool = False
    # In WSL2's own Linux file system, not /mnt/c or /mnt/d: WPS and WRF
    # write file names with colons (FILE:2026-…, met_em…:00:00.nc), which
    # Windows file systems refuse, and Linux-side I/O is much faster.
    work_dir: str = "~/nevis-wrf"
    # WPS static geography (the "mandatory high-resolution" set, ~29 GB).
    geog_dir: str = "~/nevis-wrf/WPS_GEOG"
    image: str = "nevis-wrf:4.6"
    # How external steps run. "docker" wraps each in `docker run` with the
    # work dir mounted at /work; "local" runs them as-is (inside the image).
    executor: Literal["docker", "local"] = "docker"
    domains: list[Domain]
    physics: Physics = Field(default_factory=Physics)
    gfs: Gfs = Field(default_factory=Gfs)
    # Where the atmosphere comes from. "arpege": ARPEGE's atmosphere and
    # surface, GFS's soil (both still fetched, at gfs.interval_hours).
    parent: Literal["gfs", "arpege"] = "gfs"
    arpege: Arpege = Field(default_factory=Arpege)
    run: Run = Field(default_factory=Run)
    store: Store = Field(default_factory=Store)
    downscale: list[Downscale] = []
    soil: Soil = Field(default_factory=Soil)
    # Extra namelist.input entries: {group: {key: value}}. A list gives one
    # value per main domain (9, 3, 1 km); a grid made from them (ndown, the
    # downscale) takes the value of the main domain with its grid spacing.
    namelist: dict[str, dict] = {}
    # Extra namelist.wps entries, same shape (e.g. metgrid's constants_name
    # for the aerosol-aware Thompson scheme's climatology).
    wps_namelist: dict[str, dict] = {}
    promote: Promote = Field(default_factory=Promote)

    @model_validator(mode="after")
    def _nests(self) -> "WrfConfig":
        if not self.domains:
            raise ValueError("wrf.domains: at least one domain")
        for parent, child in zip(self.domains, self.domains[1:]):
            r = parent.dx_km / child.dx_km
            if abs(r - round(r)) > 1e-6 or round(r) < 2:
                raise ValueError(f"wrf.domains: {child.name} dx must be the parent's divided by a whole number ≥ 2")
            for n, side in ((child.e_we, "e_we"), (child.e_sn, "e_sn")):
                if (n - 1) % round(r):
                    raise ValueError(f"wrf.domains: {child.name} {side}−1 must be a multiple of the ratio {round(r)}")
        if self.store.domain not in {f"d{i + 1:02d}" for i in range(len(self.domains))}:
            raise ValueError(f"wrf.store.domain {self.store.domain} is not one of the domains")
        bad = [d for d in self.soil.domains if not 1 <= d <= len(self.domains)]
        if bad:
            raise ValueError(f"wrf.soil.domains {bad}: not domains")
        for ds in self.downscale:
            if not 1 <= ds.parent <= len(self.domains):
                raise ValueError(f"wrf.downscale {ds.domain.name}: parent {ds.parent} is not a domain")
            par = self.domains[ds.parent - 1]
            r = par.dx_km / ds.domain.dx_km
            if abs(r - round(r)) > 1e-6 or round(r) < 2:
                raise ValueError(f"wrf.downscale {ds.domain.name}: dx must be its parent's divided by a whole number ≥ 2")
            if (ds.domain.e_we - 1) % round(r) or (ds.domain.e_sn - 1) % round(r):
                raise ValueError(f"wrf.downscale {ds.domain.name}: e_we−1 and e_sn−1 must be multiples of {round(r)}")
        return self

    def downscale_layout_config(self, ds: "Downscale") -> "WrfConfig":
        """The main domains down to the parent, then the downscale grid as
        its nest: what geogrid, metgrid and real.exe need to make the 1 km
        initial state that ndown starts from."""
        return self.model_copy(update={"domains": [*self.domains[:ds.parent], ds.domain], "downscale": []})


def default_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "wrf.yaml"


def load(path: str | Path | None = None) -> WrfConfig:
    p = Path(path) if path else default_path()
    with p.open(encoding="utf-8") as fh:
        return WrfConfig.model_validate(yaml.safe_load(fh) or {})
