"""Where the domains sit: one Mercator projection (true at the outer
domain's centre latitude, which suits 17 °N), each nest placed on whole
parent cells as WRF requires, and the numbers a reviewer needs to judge the
layout before spending a night of CPU on it.

WRF's sphere is R = 6370 km; positions here use it, so the corners match
what geogrid will report to within a fraction of a cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import Domain, WrfConfig

R_KM = 6370.0
# A nest must sit this many parent cells inside its parent's edge: the
# parent's own boundary zone (spec_bdy_width 5) plus room to relax.
MIN_EDGE_CELLS = 8


@dataclass(frozen=True)
class Projection:
    ref_lat: float
    ref_lon: float

    @property
    def k(self) -> float:
        return R_KM * math.cos(math.radians(self.ref_lat))

    def _y(self, lat: float) -> float:
        return self.k * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    def xy(self, lat: float, lon: float) -> tuple[float, float]:
        """km east and north of the reference point."""
        return self.k * math.radians(lon - self.ref_lon), self._y(lat) - self._y(self.ref_lat)

    def latlon(self, x: float, y: float) -> tuple[float, float]:
        lat = math.degrees(2 * math.atan(math.exp((y + self._y(self.ref_lat)) / self.k)) - math.pi / 2)
        return lat, self.ref_lon + math.degrees(x / self.k)


@dataclass(frozen=True)
class Placed:
    """A domain on the map. x0/y0 is its south-west corner (km, projection
    coordinates); i/j_parent_start are WRF's 1-based parent cell indices."""

    index: int
    spec: Domain
    parent: int                       # 1-based parent id (1 for the outer domain itself)
    ratio: int
    i_parent_start: int
    j_parent_start: int
    x0: float
    y0: float
    time_step_s: float

    @property
    def name(self) -> str:
        return f"d{self.index:02d}"

    @property
    def width_km(self) -> float:
        return (self.spec.e_we - 1) * self.spec.dx_km

    @property
    def height_km(self) -> float:
        return (self.spec.e_sn - 1) * self.spec.dx_km

    def contains(self, proj: Projection, lat: float, lon: float, margin_km: float = 0.0) -> bool:
        x, y = proj.xy(lat, lon)
        return (self.x0 + margin_km <= x <= self.x0 + self.width_km - margin_km
                and self.y0 + margin_km <= y <= self.y0 + self.height_km - margin_km)

    def bounds(self, proj: Projection) -> dict:
        s, w = proj.latlon(self.x0, self.y0)
        n, e = proj.latlon(self.x0 + self.width_km, self.y0 + self.height_km)
        return {"south": round(s, 3), "north": round(n, 3), "west": round(w, 3), "east": round(e, 3)}

    def columns(self) -> int:
        return (self.spec.e_we - 1) * (self.spec.e_sn - 1)


@dataclass(frozen=True)
class Layout:
    projection: Projection
    domains: list[Placed]

    def bounds(self) -> dict:
        return self.domains[0].bounds(self.projection)

    def work(self, lead_hours: int, levels: int) -> list[dict]:
        """Relative cost per domain: columns × levels × time steps. Only the
        ratios mean anything until a benchmark run times one hour."""
        out = []
        for d in self.domains:
            steps = math.ceil(lead_hours * 3600 / d.time_step_s)
            out.append({"domain": d.name, "dx_km": d.spec.dx_km, "columns": d.columns(), "steps": steps,
                        "work": d.columns() * levels * steps})
        total = sum(o["work"] for o in out)
        for o in out:
            o["share"] = round(o["work"] / total, 3)
        return out


def outer_time_step(dx_km: float, per_km: float) -> int:
    """WRF wants the outer time step as whole seconds that divide the hour
    evenly, so output lands exactly on the hour in every nest."""
    want = per_km * dx_km
    for dt in range(int(want), 0, -1):
        if 3600 % dt == 0:
            return dt
    return 1


def place(cfg: WrfConfig) -> Layout:
    outer = cfg.domains[0]
    proj = Projection(*outer.center)
    dt = outer_time_step(outer.dx_km, cfg.run.time_step_per_km)
    placed = [Placed(1, outer, 1, 1, 1, 1, -(outer.e_we - 1) * outer.dx_km / 2, -(outer.e_sn - 1) * outer.dx_km / 2,
                     float(dt))]
    for i, spec in enumerate(cfg.domains[1:], start=2):
        par = placed[-1]
        ratio = round(par.spec.dx_km / spec.dx_km)
        cx, cy = proj.xy(*spec.center)
        # South-west corner, snapped to the parent's cell edges.
        wx = cx - (spec.e_we - 1) * spec.dx_km / 2
        wy = cy - (spec.e_sn - 1) * spec.dx_km / 2
        ii = round((wx - par.x0) / par.spec.dx_km)
        jj = round((wy - par.y0) / par.spec.dx_km)
        cells_x, cells_y = (spec.e_we - 1) // ratio, (spec.e_sn - 1) // ratio
        if (ii < MIN_EDGE_CELLS or jj < MIN_EDGE_CELLS
                or ii + cells_x > par.spec.e_we - 1 - MIN_EDGE_CELLS
                or jj + cells_y > par.spec.e_sn - 1 - MIN_EDGE_CELLS):
            raise ValueError(f"wrf.domains: {spec.name} does not fit inside {par.spec.name} with "
                             f"{MIN_EDGE_CELLS} cells to spare; move its centre or enlarge the parent")
        placed.append(Placed(i, spec, par.index, ratio, ii + 1, jj + 1,
                             par.x0 + ii * par.spec.dx_km, par.y0 + jj * par.spec.dx_km, par.time_step_s / ratio))
    return Layout(proj, placed)
