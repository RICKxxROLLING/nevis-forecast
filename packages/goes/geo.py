"""GOES fixed-grid geolocation and reprojection to a regular lat/lon grid.

Projection parameters are always read from the file's
`goes_imager_projection` variable, never hardcoded: GOES-19 replaced GOES-16
at 75.2 °W → 75.0 °W, and a future satellite swap must not silently shift
every pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pyproj import Proj
from scipy.ndimage import map_coordinates

EARTH_KM_PER_DEG = 111.32


def _scalar(v) -> float:
    return float(np.asarray(v).ravel()[0])


def _text(v) -> str:
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        v = v.ravel()[0]
        return v.decode() if isinstance(v, bytes) else str(v)
    return str(v)


@dataclass(frozen=True)
class GeosProjection:
    height_m: float          # perspective_point_height
    semi_major_m: float
    semi_minor_m: float
    lon_0: float
    sweep: str

    @classmethod
    def from_attrs(cls, attrs) -> "GeosProjection":
        return cls(
            height_m=_scalar(attrs["perspective_point_height"]),
            semi_major_m=_scalar(attrs["semi_major_axis"]),
            semi_minor_m=_scalar(attrs["semi_minor_axis"]),
            lon_0=_scalar(attrs["longitude_of_projection_origin"]),
            sweep=_text(attrs["sweep_angle_axis"]),
        )

    def _proj(self) -> Proj:
        return Proj(proj="geos", h=self.height_m, lon_0=self.lon_0, a=self.semi_major_m,
                    b=self.semi_minor_m, sweep=self.sweep)

    def to_scan_angles(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        """Scan angles (x, y) in radians, as the file's x/y coordinates are.
        Points off the visible disk come back as non-finite."""
        lon = np.asarray(lon, dtype="float64")
        shape = lon.shape
        x, y = self._proj()(np.atleast_1d(lon), np.atleast_1d(np.asarray(lat, dtype="float64")))
        x = np.array(x, dtype="float64") / self.height_m
        y = np.array(y, dtype="float64") / self.height_m
        bad = ~np.isfinite(x) | ~np.isfinite(y) | (np.abs(x) > 1e20)
        x[bad] = np.nan
        y[bad] = np.nan
        return x.reshape(shape), y.reshape(shape)


@dataclass(frozen=True)
class AxisScale:
    """x = index * scale + offset (the file's packed int16 coordinates)."""

    scale: float
    offset: float
    n: int

    def index(self, angle):
        return (np.asarray(angle) - self.offset) / self.scale


@dataclass(frozen=True)
class Grid:
    """North-up regular lat/lon grid: row 0 is lat_max, col 0 is lon_min."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    step_deg: float

    @property
    def lats(self) -> np.ndarray:
        n = int(round((self.lat_max - self.lat_min) / self.step_deg)) + 1
        return self.lat_max - np.arange(n) * self.step_deg

    @property
    def lons(self) -> np.ndarray:
        n = int(round((self.lon_max - self.lon_min) / self.step_deg)) + 1
        return self.lon_min + np.arange(n) * self.step_deg

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.lats), len(self.lons)

    @property
    def km_per_pixel(self) -> float:
        mid = math.radians((self.lat_min + self.lat_max) / 2)
        return self.step_deg * EARTH_KM_PER_DEG * math.sqrt(math.cos(mid))

    def fractional_index(self, lat: float, lon: float) -> tuple[float, float]:
        return (self.lat_max - lat) / self.step_deg, (lon - self.lon_min) / self.step_deg

    def disk_mask(self, lat: float, lon: float, radius_km: float) -> np.ndarray:
        la, lo = np.meshgrid(self.lats, self.lons, indexing="ij")
        dy = (la - lat) * EARTH_KM_PER_DEG
        dx = (lo - lon) * EARTH_KM_PER_DEG * math.cos(math.radians(lat))
        m = dx * dx + dy * dy <= radius_km * radius_km
        if not m.any():  # radius below a pixel: take the nearest one
            r, c = self.fractional_index(lat, lon)
            m[int(round(r)), int(round(c))] = True
        return m

    def contains(self, lat: float, lon: float) -> bool:
        return self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max


@dataclass(frozen=True)
class Subset:
    """The block of fixed-grid pixels to read, and how to resample it."""

    row0: int
    row1: int   # exclusive
    col0: int
    col1: int   # exclusive
    rows_f: np.ndarray  # fractional row of each target pixel, relative to row0
    cols_f: np.ndarray


def plan_subset(proj: GeosProjection, xs: AxisScale, ys: AxisScale, grid: Grid, margin: int = 2) -> Subset:
    la, lo = np.meshgrid(grid.lats, grid.lons, indexing="ij")
    x, y = proj.to_scan_angles(lo, la)
    if np.isnan(x).any():
        raise ValueError("part of the domain is off the satellite's visible disk")
    ci = xs.index(x)
    ri = ys.index(y)
    r0 = max(int(math.floor(np.nanmin(ri))) - margin, 0)
    r1 = min(int(math.ceil(np.nanmax(ri))) + margin + 1, ys.n)
    c0 = max(int(math.floor(np.nanmin(ci))) - margin, 0)
    c1 = min(int(math.ceil(np.nanmax(ci))) + margin + 1, xs.n)
    return Subset(r0, r1, c0, c1, ri - r0, ci - c0)


def resample(block: np.ndarray, sub: Subset) -> np.ndarray:
    """Bilinear resampling of a fixed-grid block onto the target grid. A
    target pixel touching a missing source pixel is missing, not smoothed
    over."""
    good = np.isfinite(block)
    filled = np.where(good, block, 0.0)
    coords = np.stack([sub.rows_f, sub.cols_f])
    val = map_coordinates(filled, coords, order=1, mode="nearest")
    w = map_coordinates(good.astype("float64"), coords, order=1, mode="nearest")
    # Target pixels beyond the file's edge (a sector such as CONUS ends
    # inside the domain) are missing, not the edge column repeated.
    h, wd = block.shape
    outside = (sub.rows_f < -0.5) | (sub.rows_f > h - 0.5) | (sub.cols_f < -0.5) | (sub.cols_f > wd - 0.5)
    out = np.where((w > 0.999) & ~outside, val, np.nan)
    return out.astype("float32")


def bilinear_point(field: np.ndarray, grid: Grid, lat: float, lon: float) -> float:
    r, c = grid.fractional_index(lat, lon)
    v = map_coordinates(np.nan_to_num(field, nan=np.nanmean(field) if np.isfinite(field).any() else 0.0),
                        [[r], [c]], order=1, mode="nearest")
    return float(v[0])
