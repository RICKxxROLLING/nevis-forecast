"""Process memory in status.json, and the float32 STEPS output."""

import sys

import numpy as np
import pytest

from nevis_forecast.obs.service import process_memory


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc is Linux only")
def test_process_memory_reads_proc():
    m = process_memory()
    assert m["rss_mb"] > 0 and m["peak_rss_mb"] >= m["rss_mb"] and m["threads"] >= 1


def test_advection_ensemble_stays_float32():
    from nevis_forecast.config import NowcastParams
    from nevis_forecast.nowcast.engine import _advection_ensemble

    rate = np.zeros((20, 20))
    rate[8:12, 8:12] = 5.0
    V = np.ones((2, 20, 20))
    out = _advection_ensemble(rate, V, 3, NowcastParams(members=2), np.random.default_rng(1))
    assert out.dtype == np.float32 and np.isfinite(out).all()
