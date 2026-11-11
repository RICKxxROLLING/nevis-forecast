"""Verification scores. Every score is computed over the SAME set of cases
for all forecasts being compared, or the comparison is meaningless."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Scores:
    n: int
    hits: int
    misses: int
    false_alarms: int
    correct_negatives: int
    csi: float | None
    pod: float | None
    far: float | None
    bias: float | None
    brier: float | None
    mae_mm: float | None
    base_rate: float | None


def _ratio(a: float, b: float) -> float | None:
    return None if b == 0 else a / b


def score(observed: pd.Series, amount: pd.Series | None, prob: pd.Series | None, threshold: float) -> Scores:
    """observed: window totals (mm). amount: forecast totals (mm), or None for
    a purely probabilistic forecast. prob: P(> threshold), or None for a
    deterministic one (then 0/1 from amount is used for Brier)."""
    obs_yes = observed > threshold
    if amount is not None:
        fc_yes = amount > threshold
    else:
        fc_yes = prob >= 0.5
    if prob is None:
        prob = fc_yes.astype(float)
    hits = int((fc_yes & obs_yes).sum())
    misses = int((~fc_yes & obs_yes).sum())
    fa = int((fc_yes & ~obs_yes).sum())
    cn = int((~fc_yes & ~obs_yes).sum())
    n = len(observed)
    return Scores(
        n=n, hits=hits, misses=misses, false_alarms=fa, correct_negatives=cn,
        csi=_ratio(hits, hits + misses + fa),
        pod=_ratio(hits, hits + misses),
        far=_ratio(fa, hits + fa),
        bias=_ratio(hits + fa, hits + misses),
        brier=float(np.mean((prob.to_numpy(float) - obs_yes.to_numpy(float)) ** 2)) if n else None,
        mae_mm=float(np.mean(np.abs(amount - observed))) if (amount is not None and n) else None,
        base_rate=float(obs_yes.mean()) if n else None,
    )


def brier_skill(brier: float | None, reference: float | None) -> float | None:
    if brier is None or reference in (None, 0):
        return None
    return 1.0 - brier / reference
