"""Le Moule's individual sweeps decode with the bundled Météo-France
tables: angle, geometry and beam height from real files (2026-11-30)."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("eccodes")

from nevis_forecast.goes import sweeps  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "mf_sweeps"


@pytest.mark.parametrize("tour, elev, t", [("F", 0.0, datetime(2026, 11, 30, 17, 24, 43, tzinfo=UTC)),
                                           ("E", 0.8, datetime(2026, 11, 30, 17, 23, 40, tzinfo=UTC))])
def test_reads_a_real_sweep(tour, elev, t):
    s = sweeps.read(FIX / f"st90_PAG_{tour}_202611301725.bufr.gz")
    assert s.elevation_deg == elev and s.time == t
    assert s.dbz.shape == (720, 400) and s.azimuth_step_deg == 0.5 and s.gate_km == 1.0
    assert abs(s.lat - 16.314) < 0.01 and abs(s.lon + 61.349) < 0.01
    assert np.isnan(s.dbz[:, -1]).all()                          # last gate is the missing marker
    finite = s.dbz[np.isfinite(s.dbz)]
    assert finite.min() == sweeps.NO_ECHO and 15 < finite.max() < 80
    assert ((finite > 0) & (finite < 80)).sum() > 1000            # real echoes, in dBZ


def test_beam_height_over_nevis():
    s = sweeps.read(FIX / "st90_PAG_F_202611301725.bufr.gz")
    _, r, h = s.at(17.15, -62.58)
    assert 159 < r < 163 and 1.4 < h < 1.7
    s.elevation_deg = 0.8
    assert 3.6 < float(s.beam_height_km(r)) < 4.0
