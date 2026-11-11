"""Rain-rate PROXY from 10.3 µm brightness temperature.

This is not a measurement. It maps cloud-top temperature to a rain rate with
the Auto-Estimator power law (Vicente, Scofield & Menzel 1998):

    R = a · exp(-b · T^c)   mm/h,  a = 1.1183e11, b = 3.6382e-2, c = 1.2

The law was fitted to deep convection. Cold tops rain; warm tops are assumed
dry. That is exactly where it is weakest for Nevis: much of the island's rain
falls from shallow trade-wind showers whose tops are 270–285 K and which this
proxy cannot see at all. Expect it to miss those. Calibrate `max_tb_k` and the
coefficients against the Tempest once it exists, and bump `version` when you
do, so scores before and after are never pooled.
"""

from __future__ import annotations

import numpy as np
from nevis_forecast.config import ProxyParams


def rain_rate(tb_k: np.ndarray, p: ProxyParams) -> np.ndarray:
    tb = np.asarray(tb_k, dtype="float64")
    with np.errstate(over="ignore", invalid="ignore"):
        r = p.a * np.exp(-p.b * np.power(np.clip(tb, 150, 350), p.c))
    r = np.where(tb <= p.max_tb_k, np.minimum(r, p.cap_mm_h), 0.0)
    return np.where(np.isfinite(tb), r, np.nan)
