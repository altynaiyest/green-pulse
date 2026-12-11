"""Stage 3: the 'blind spot' — estimating PM2.5 where there is no sensor."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from .data import ALERT_THRESHOLD, STATION_COORDS, haversine_km

STATIONS = sorted(STATION_COORDS)
DIST = pd.DataFrame([[haversine_km(STATION_COORDS[a], STATION_COORDS[b]) for b in STATIONS] for a in STATIONS],
                    index=STATIONS, columns=STATIONS)


def wide_pm(sd: pd.DataFrame) -> pd.DataFrame:
    return sd.pivot(index="date", columns="station", values="PM2.5")[STATIONS]


def idw_features(pm: pd.DataFrame, target: str, network: list[str], power: float = 2.0) -> pd.DataFrame:
    """Features for estimating PM2.5 at `target` from sensors in `network` (target excluded)."""
    net = [s for s in network if s != target]
    d = DIST.loc[target, net].values
    w = 1 / d ** power
    vals = pm[net].values
    mask = ~np.isnan(vals)
    idw = np.nansum(vals * w, axis=1) / np.maximum((mask * w).sum(1), 1e-9)
    order = np.argsort(d)
    near3 = np.nanmean(vals[:, order[:3]], axis=1)
    lat, lon = STATION_COORDS[target]
    return pd.DataFrame({"idw": idw, "near3": near3, "net_mean": np.nanmean(vals, 1), "net_max": np.nanmax(vals, 1),
                         "nn_km": d.min(), "mean3_km": np.sort(d)[:3].mean(), "lat": lat, "lon": lon,
                         "n_available": mask.sum(1)}, index=pm.index)


def loso_predictions(sd: pd.DataFrame, cutoff: str = "2016-03-01", seed: int = 0,
                     sample_weight_fn=None) -> pd.DataFrame:
    """Leave-one-station-out: pretend each station does not exist, estimate it from the others.

    Training rows: the other 11 stations before `cutoff` (each estimated from the remaining 10).
    Test rows: the held-out station from `cutoff` on, estimated from the 11 others.
    Weather is the city-mean of the day (a no-sensor district would still have a forecast)."""
    pm = wide_pm(sd)
    wx = sd.groupby("date")[["TEMP", "PRES", "DEWP", "WSPM", "RAIN"]].mean()
    heating = sd.groupby("date")["heating"].first()
    out = []
    for target in STATIONS:
        others = [s for s in STATIONS if s != target]
        tr = []
        for t in others:
            f = idw_features(pm, t, others).join(wx)
            f["y"] = pm[t]; f["station"] = t
            tr.append(f[f.index < cutoff])
        tr = pd.concat(tr).dropna(subset=["y", "idw"])
        te = idw_features(pm, target, STATIONS).join(wx)
        te["y"] = pm[target]; te["station"] = target
        te = te[te.index >= cutoff].dropna(subset=["y", "idw"])
        cols = [c for c in tr.columns if c not in ("y", "station")]
        w = None if sample_weight_fn is None else sample_weight_fn(tr)
        mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=seed)
        mdl.fit(tr[cols], np.log1p(tr["y"]), sample_weight=w)
        te["pred"] = np.expm1(mdl.predict(te[cols]))
        te["pred_idw"] = te["idw"]
        te["heating"] = heating.reindex(te.index).values
        out.append(te.reset_index())
    return pd.concat(out, ignore_index=True)


def add_errors(p: pd.DataFrame, pred_col: str = "pred", thr: float = ALERT_THRESHOLD, delta: float = 0.0,
               group_col: str = "sparse") -> pd.DataFrame:
    p = p.copy()
    p["abs_err"] = (p[pred_col] - p["y"]).abs()
    t = thr - delta * p[group_col] if group_col in p else thr
    p["pred_alert"] = (p[pred_col] > t).astype(int)
    p["true_alert"] = (p["y"] > thr).astype(int)
    return p


def group_rates(p: pd.DataFrame) -> dict:
    pos = p[p.true_alert == 1]; neg = p[p.true_alert == 0]
    return {"mae": p.abs_err.mean(), "fnr": 1 - pos.pred_alert.mean() if len(pos) else np.nan,
            "fpr": neg.pred_alert.mean() if len(neg) else np.nan, "n": len(p), "n_alert": len(pos)}


def _day_stats(p: pd.DataFrame, mask: pd.Series, days: np.ndarray) -> np.ndarray:
    """Per-day sufficient statistics: [sum_abs_err, n, n_pos, n_missed, n_neg, n_false_alarm, sum_y]."""
    q = p[mask]
    g = q.groupby("date")
    st = pd.DataFrame({
        "err": g["abs_err"].sum(), "n": g.size(),
        "pos": g["true_alert"].sum(),
        "miss": g.apply(lambda x: ((x.true_alert == 1) & (x.pred_alert == 0)).sum(), include_groups=False),
        "neg": g.apply(lambda x: (x.true_alert == 0).sum(), include_groups=False),
        "fa": g.apply(lambda x: ((x.true_alert == 0) & (x.pred_alert == 1)).sum(), include_groups=False),
        "ysum": g["y"].sum(),
    }).reindex(days).fillna(0)
    return st.values


def _metric_from_stats(tot: np.ndarray, metric: str) -> float:
    err, n, pos, miss, neg, fa, ysum = tot
    return {"mae": err / max(n, 1), "nmae": err / max(ysum, 1e-9), "fnr": miss / pos if pos else np.nan,
            "fpr": fa / neg if neg else np.nan}[metric]


def _boot_weights(n_days: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=n_boot)  # (n_boot, n_days)


def gap_bootstrap(p: pd.DataFrame, metric: str, group_col: str = "sparse", n_boot: int = 2000, seed: int = 0,
                  mask1=None, mask0=None):
    """Gap = metric(group 1) - metric(group 0), with a 95 % CI from a *day-block* bootstrap
    (whole days are resampled, so same-day correlation between stations is kept)."""
    days = np.sort(p["date"].unique())
    m1 = p[group_col] == 1 if mask1 is None else mask1
    m0 = p[group_col] == 0 if mask0 is None else mask0
    s1, s0 = _day_stats(p, m1, days), _day_stats(p, m0, days)
    a, b = _metric_from_stats(s1.sum(0), metric), _metric_from_stats(s0.sum(0), metric)
    W = _boot_weights(len(days), n_boot, seed)
    t1, t0 = W @ s1, W @ s0
    bs = np.array([_metric_from_stats(x, metric) - _metric_from_stats(y, metric) for x, y in zip(t1, t0)])
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return {"gap": float(a - b), "ci_low": float(lo), "ci_high": float(hi), "group1": float(a), "group0": float(b)}


def metric_ci(p: pd.DataFrame, metric: str, mask=None, n_boot: int = 2000, seed: int = 0):
    days = np.sort(p["date"].unique())
    s = _day_stats(p, pd.Series(True, index=p.index) if mask is None else mask, days)
    W = _boot_weights(len(days), n_boot, seed)
    bs = np.array([_metric_from_stats(x, metric) for x in W @ s])
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return {"value": float(_metric_from_stats(s.sum(0), metric)), "ci_low": float(lo), "ci_high": float(hi)}


def proxy_auc(df: pd.DataFrame, features: list[str], group_col: str = "sparse") -> pd.Series:
    """How well does each single feature reveal group membership? AUC (0.5 = no information)."""
    out = {}
    for f in features:
        a = roc_auc_score(df[group_col], df[f])
        out[f] = max(a, 1 - a)
    return pd.Series(out).sort_values(ascending=False)
