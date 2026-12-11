"""Stage 4: drift detection with PSI and the two-sample Kolmogorov-Smirnov test."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_WARN, PSI_ALERT = 0.10, 0.25   # common rule of thumb
KS_ALPHA = 0.01


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins taken from the reference sample."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def check_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        p = psi(reference[col], current[col])
        ks = ks_2samp(reference[col].dropna(), current[col].dropna())
        status = "alert" if (p >= PSI_ALERT and ks.pvalue < KS_ALPHA) else (
            "warn" if (p >= PSI_WARN or ks.pvalue < KS_ALPHA) else "ok")
        rows.append({"feature": col, "psi": p, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                     "status": status})
    return pd.DataFrame(rows).set_index("feature")


# ---- sensor degradation scenarios (applied to one station's PM2.5 series) ----
def degrade(x: pd.Series, kind: str, rng: np.random.Generator, strength: float = 1.0) -> pd.Series:
    x = x.copy()
    if kind == "gain":          # calibration drift: sensor over-reads by 40 %
        return x * (1 + 0.4 * strength)
    if kind == "stuck":         # sensor freezes at its last value
        return pd.Series(np.full(len(x), x.iloc[0]), index=x.index)
    if kind == "noise":         # optical sensor ageing: multiplicative noise
        return (x * np.exp(rng.normal(0, 0.5 * strength, len(x)))).clip(lower=0)
    if kind == "dropout_low":   # saturation / clipping of high readings at 150
        return x.clip(upper=150)
    if kind == "gradual":       # +1 % bias per day
        return x * (1 + 0.01 * strength * np.arange(len(x)))
    raise ValueError(kind)
