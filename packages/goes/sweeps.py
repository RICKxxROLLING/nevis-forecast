"""Individual Météo-France radar sweeps (PAG), decoded.

Each archived `st90_PAG_<tour>_*.bufr.gz` holds three BUFR messages for
one antenna turn of Le Moule: clutter-corrected reflectivity (read here),
then its spread and the radial velocity (not read yet). They use
Météo-France local descriptors (centre 85, local tables v12), shipped as
ecCodes definitions in `mf_bufr/` (see its NOTICE).

Checked 2026-11-30 against the files themselves: tours A–F are 12.0, 4.4,
3.0, 1.6, 0.8 and 0.0°. Each reflectivity sweep is 720 azimuths (0.5°,
row 0 = north, clockwise) × 400 range gates of 1 km. Pixel values 0–10
carry no echo; v ≥ 11 is the band [v − 11, v − 10] dBZ; 2³¹ − 1 is missing.
S-band (2.82 GHz), 1.24° beam. Low sweeps still show the mountains of
Basse-Terre and Dominica as clutter.
"""

from __future__ import annotations

import gzip
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

import numpy as np

EFFECTIVE_EARTH_KM = 6371.0 * 4 / 3
NO_ECHO = -10.0
_DEFS_SET = False


def _use_mf_tables() -> None:
    """Put the Météo-France local tables ahead of ecCodes' own, once. Normally
    done before ecCodes starts (nevis_forecast/__init__); this is the
    fallback for a process that set its own ECCODES_EXTRA_DEFINITION_PATH."""
    global _DEFS_SET
    if _DEFS_SET or "mf_bufr" in os.environ.get("ECCODES_EXTRA_DEFINITION_PATH", ""):
        return
    import eccodes

    ours = str(files("nevis_forecast.goes").joinpath("mf_bufr"))
    eccodes.codes_set_definitions_path(ours + os.pathsep + eccodes.codes_definition_path())
    _DEFS_SET = True


def messages(raw: bytes) -> list[bytes]:
    out, i = [], 0
    while (j := raw.find(b"BUFR", i)) >= 0:
        n = int.from_bytes(raw[j + 4:j + 7], "big")
        out.append(raw[j:j + n])
        i = j + n
    return out


@dataclass
class Sweep:
    time: datetime
    elevation_deg: float
    lat: float
    lon: float
    height_m: float
    azimuth_step_deg: float
    gate_km: float
    dbz: np.ndarray            # (azimuths × gates); NO_ECHO where nothing seen, NaN missing

    def beam_height_km(self, range_km: np.ndarray | float) -> np.ndarray:
        """Height of the beam centre above sea level (4/3 Earth)."""
        r = np.asarray(range_km, dtype=float)
        e = math.radians(self.elevation_deg)
        return (np.sqrt(r ** 2 + EFFECTIVE_EARTH_KM ** 2 + 2 * r * EFFECTIVE_EARTH_KM * math.sin(e))
                - EFFECTIVE_EARTH_KM + self.height_m / 1000)

    def latlon(self) -> tuple[np.ndarray, np.ndarray]:
        """Gate centres (flat-earth offsets; < 0.5 km off at 260 km)."""
        az = np.radians((np.arange(self.dbz.shape[0]) + 0.5) * self.azimuth_step_deg)
        rg = (np.arange(self.dbz.shape[1]) + 0.5) * self.gate_km
        A, R = np.meshgrid(az, rg, indexing="ij")
        lat = self.lat + R * np.cos(A) / 111.2
        lon = self.lon + R * np.sin(A) / (111.2 * math.cos(math.radians(self.lat)))
        return lat, lon

    def at(self, lat: float, lon: float) -> tuple[float, float, float]:
        """(dBZ, range km, beam height km) at the gate over a point."""
        dy = (lat - self.lat) * 111.2
        dx = (lon - self.lon) * 111.2 * math.cos(math.radians(self.lat))
        r = math.hypot(dx, dy)
        a = (math.degrees(math.atan2(dx, dy)) + 360) % 360
        i = min(int(a / self.azimuth_step_deg), self.dbz.shape[0] - 1)
        j = int(r / self.gate_km)
        v = float(self.dbz[i, j]) if j < self.dbz.shape[1] else float("nan")
        return v, r, float(self.beam_height_km(r))


def read(path: str | Path) -> Sweep:
    import eccodes

    _use_mf_tables()
    msg = messages(gzip.decompress(Path(path).read_bytes()))[0]
    h = eccodes.codes_new_from_message(msg)
    try:
        eccodes.codes_set(h, "unpack", 1)
        g = lambda k: eccodes.codes_get(h, k)  # noqa: E731
        t = datetime(g("#1#year"), g("#1#month"), g("#1#day"), g("#1#hour"), g("#1#minute"), g("#1#second"),
                     tzinfo=timezone.utc)
        n_lut = int(g("extendedDelayedDescriptorReplicationFactor"))
        rows, cols = int(g("numberOfPixelsPerColumn")), int(g("numberOfPixelsPerRow"))
        pv = eccodes.codes_get_array(h, "pixelValue4Bits")
        sw = Sweep(time=t, elevation_deg=float(g("antennaElevation")), lat=float(g("#1#latitude")),
                   lon=float(g("#1#longitude")), height_m=float(g("#1#height")),
                   azimuth_step_deg=float(g("mfIncrementDeLAzimutEntreChaqueTirDeLImagePolaire")),
                   gate_km=float(g("mfLongueurDeLaPorteDistanceApresIntegration")) / 1000,
                   dbz=np.empty(0))
    finally:
        eccodes.codes_release(h)
    data = pv[n_lut:n_lut + rows * cols].astype("float64").reshape(rows, cols)
    missing = data >= 2**31 - 1
    dbz = np.where(data >= 11, data - 10.5, NO_ECHO)
    dbz[missing] = np.nan
    sw.dbz = dbz.astype("float32")
    return sw
