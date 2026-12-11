# %% [markdown]
# # Green Pulse — Stage 3: Is the model blind where there are no sensors?
#
# **Thesis.** *Where there are no sensors, the model is blind, and the blind spot is not random.*
#
# **Set-up.** City decisions (alerts, school closures) are made for every district, including those
# without a monitor. We simulate a "district without a sensor" by **leave-one-station-out (LOSO)**:
# each of the 12 stations is hidden in turn and its daily PM2.5 is estimated from the other stations
# (inverse-distance-weighted readings + city weather → gradient boosting). Train period 2013-03..2016-02
# (other stations only), test period 2016-03..2017-02 (hidden station).
#
# **Sensitive attribute (group).** *Sparse* = a station with fewer than 3 other sensors within 15 km
# (Changping, Dingling, Huairou, Shunyi — the suburban/rural edge of the network) vs *dense* (8 urban stations).
#
# **Fairness metrics** (both with 95 % day-block bootstrap CIs, 2,000 resamples):
# 1. **Error gap**: MAE(sparse) − MAE(dense), and the same for normalised MAE (MAE / mean PM2.5);
# 2. **Missed-alert gap** (equal opportunity): FNR(sparse) − FNR(dense), where FNR = share of real
#    alert days (> 150 µg/m³) that the estimate misses.

# %%
import sys, pathlib, itertools
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import spearmanr

from greenpulse.data import build_all, station_density_table, model_frame, temporal_split
from greenpulse.fairness import (loso_predictions, add_errors, gap_bootstrap, metric_ci, group_rates, proxy_auc,
                                 STATIONS)
from greenpulse.generative import to_gen_space, X_COLS, label_from_gen, alert_clf
from greenpulse.utils import savefig, save_json, mean_sd, SEEDS

sns.set_theme(style="whitegrid")
sd, cd = build_all()
dens = station_density_table()
display(dens)

# %% [markdown]
# ## 1. LOSO estimates (5 seeds; cached)

# %%
cache = pathlib.Path("../data/processed/loso_seed{}.csv")
preds = {}
for s in SEEDS:
    f = pathlib.Path(str(cache).format(s))
    if f.exists():
        preds[s] = pd.read_csv(f, parse_dates=["date"])
    else:
        preds[s] = loso_predictions(sd, seed=s)
        preds[s].to_csv(f, index=False)
for s in SEEDS:
    preds[s] = add_errors(preds[s].drop(columns=[c for c in ["sparse", "n_within_15km"] if c in preds[s]])
                          .join(dens[["sparse", "n_within_15km"]], on="station"))
p = preds[0]
print(p.shape)

# %%
per_station = p.groupby("station").apply(lambda g: pd.Series(group_rates(g)), include_groups=False)
per_station["mean_pm"] = p.groupby("station")["y"].mean()
per_station["nmae"] = per_station["mae"] / per_station["mean_pm"]
per_station = per_station.join(dens).sort_values("nn_km")
display(per_station.round(3))
rho_mae = spearmanr(per_station["nn_km"], per_station["mae"])
rho_nmae = spearmanr(per_station["nn_km"], per_station["nmae"])
print("Spearman(nn distance, MAE)  =", round(rho_mae.statistic, 3), "p =", round(rho_mae.pvalue, 4))
print("Spearman(nn distance, nMAE) =", round(rho_nmae.statistic, 3), "p =", round(rho_nmae.pvalue, 4))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, col in zip(axes, ["mae", "fnr"]):
    c = per_station["sparse"].map({0: "steelblue", 1: "crimson"})
    ax.scatter(per_station["nn_km"], per_station[col], c=c, s=60)
    for s_, r in per_station.iterrows():
        ax.annotate(s_, (r["nn_km"], r[col]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="distance to nearest other sensor (km)", ylabel=col.upper(),
           title=f"Hidden-station {col.upper()} vs sensor isolation (red = sparse)")
plt.tight_layout(); savefig(fig, "s3_error_vs_isolation.png"); plt.show()

# %% [markdown]
# ## 2. Fairness metrics with 95 % bootstrap intervals

# %%
metrics = {}
for m in ["mae", "nmae", "fnr", "fpr"]:
    metrics[m] = gap_bootstrap(p, m)
display(pd.DataFrame(metrics).T.round(3))
seed_gaps = {m: mean_sd([gap_bootstrap(preds[s], m, n_boot=200)["gap"] for s in SEEDS]) for m in ["mae", "nmae", "fnr"]}
print("gap across 5 seeds:", {k: f"{v['mean']:.3f} ± {v['sd']:.3f}" for k, v in seed_gaps.items()})

# naive IDW (no learning) for comparison
pi = add_errors(p.assign(pred=p["pred_idw"]))
metrics_idw = {m: gap_bootstrap(pi, m) for m in ["mae", "nmae", "fnr"]}
display(pd.DataFrame(metrics_idw).T.round(3))

# %% [markdown]
# ## 3. Is the blind spot random? An exact permutation test
# If being "sparse" did not matter, any 4 stations would show a gap as large as the real sparse group.
# We compute the MAE and FNR gaps for **all C(12,4) = 495** possible groups of 4 stations.

# %%
st_err = p.groupby("station").agg(err=("abs_err", "sum"), n=("abs_err", "size"))
st_alert = p[p.true_alert == 1].groupby("station").agg(miss=("pred_alert", lambda x: (x == 0).sum()), pos=("pred_alert", "size"))
real_sparse = tuple(sorted(dens.index[dens["sparse"] == 1]))
perm = []
for combo in itertools.combinations(STATIONS, 4):
    inn = st_err.index.isin(combo)
    mae_gap = st_err[inn].err.sum() / st_err[inn].n.sum() - st_err[~inn].err.sum() / st_err[~inn].n.sum()
    ina = st_alert.index.isin(combo)
    fnr_gap = st_alert[ina].miss.sum() / st_alert[ina].pos.sum() - st_alert[~ina].miss.sum() / st_alert[~ina].pos.sum()
    perm.append({"combo": combo, "mae_gap": mae_gap, "fnr_gap": fnr_gap, "is_real": combo == real_sparse})
perm = pd.DataFrame(perm)
obs = perm[perm.is_real].iloc[0]
p_mae = (perm.mae_gap >= obs.mae_gap).mean()
p_fnr = (perm.fnr_gap >= obs.fnr_gap).mean()
print(f"observed MAE gap {obs.mae_gap:.2f}, exact one-sided p = {p_mae:.3f}")
print(f"observed FNR gap {obs.fnr_gap:.3f}, exact one-sided p = {p_fnr:.3f}")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, col, pv in [(axes[0], "mae_gap", p_mae), (axes[1], "fnr_gap", p_fnr)]:
    ax.hist(perm[col], bins=40, color="grey")
    ax.axvline(obs[col], color="crimson", lw=2, label=f"real sparse group (p={pv:.3f})")
    ax.set(title=f"{col}: all 495 groups of 4 stations"); ax.legend()
plt.tight_layout(); savefig(fig, "s3_permutation.png"); plt.show()

# %% [markdown]
# ## 4. Intersectional subgroup: sensor density × heating season
# Heating-season smog is driven by local coal/biomass burning and shallow inversions, so it is
# more *local* — exactly when distant sensors say least about an unmonitored place.

# %%
cells = {}
for sp in (0, 1):
    for ht in (0, 1):
        mask = (p["sparse"] == sp) & (p.heating == ht)
        name = f"{'sparse' if sp else 'dense'} × {'heating' if ht else 'non-heating'}"
        cells[name] = {"n": int(mask.sum()), "n_alert": int((mask & (p.true_alert == 1)).sum()),
                       **{m: metric_ci(p, m, mask=mask) for m in ["mae", "nmae", "fnr"]}}
cell_tbl = pd.DataFrame({k: {"n": v["n"], "alert days": v["n_alert"],
                             **{m: f"{v[m]['value']:.3f} [{v[m]['ci_low']:.3f}, {v[m]['ci_high']:.3f}]" for m in ["mae", "nmae", "fnr"]}}
                         for k, v in cells.items()}).T
display(cell_tbl)
inter_gap = {m: gap_bootstrap(p, m, mask1=(p["sparse"] == 1) & (p.heating == 1), mask0=(p["sparse"] == 0) & (p.heating == 1))
             for m in ["mae", "fnr"]}
print("sparse vs dense within heating season:", inter_gap)

# %% [markdown]
# ## 5. Proxy feature: what reveals "sparse" when no station ID is given?
# The next-day alert model (Stage 2/4) never sees the station name. Which of its input features
# nevertheless encode the group? AUC of each single feature for predicting sparse vs dense (0.5 = none).

# %%
md = model_frame(sd).join(dens[["sparse"]], on="station")
Gm = to_gen_space(md)
Gm["sparse"] = md["sparse"].values
pa = proxy_auc(Gm, X_COLS)
display(pa.round(3).to_frame("AUC"))
PROXY = pa.index[0]
fig, ax = plt.subplots(figsize=(6, 3.5))
for g, lab in [(0, "dense"), (1, "sparse")]:
    sns.kdeplot(Gm.loc[Gm["sparse"] == g, PROXY], ax=ax, label=lab, fill=True, alpha=.3)
ax.set_title(f"Proxy feature: {PROXY} (single-feature AUC {pa.iloc[0]:.2f})"); ax.legend()
savefig(fig, "s3_proxy.png"); plt.show()

# %% [markdown]
# ## 6. The deployed alert model, by group (at monitored stations, test year)

# %%
tr, te = temporal_split(md)
Gtr, Gte = to_gen_space(tr), to_gen_space(te)
alert_rows = []
for s in SEEDS:
    clf = alert_clf(s).fit(Gtr[X_COLS].values, label_from_gen(Gtr))
    prob = clf.predict_proba(Gte[X_COLS].values)[:, 1]
    q = pd.DataFrame({"date": te["date"].values, "station": te["station"].values, "y": te["pm25_next"].values,
                      "sparse": te["sparse"].values, "true_alert": label_from_gen(Gte), "pred_alert": (prob >= 0.35).astype(int),
                      "abs_err": 0.0, "prob": prob})
    alert_rows.append(q)
q0 = alert_rows[0]
alert_gap = {m: gap_bootstrap(q0, m) for m in ["fnr", "fpr"]}
alert_gap_seeds = {m: mean_sd([gap_bootstrap(q, m, n_boot=100)["gap"] for q in alert_rows]) for m in ["fnr", "fpr"]}
display(pd.DataFrame(alert_gap).T.round(3)); print(alert_gap_seeds)

# %% [markdown]
# ## 7. Mitigation: a lower alert threshold for unmonitored-like (sparse) areas
# The estimate for sparse places is systematically biased low on smog days (it is pulled towards the
# cleaner/average neighbours), so many alerts are missed. Mitigation: issue an alert in sparse areas
# when the estimate exceeds 150 − δ. Trade-off: fewer missed alerts vs more false alarms.

# %%
curve = []
for delta in range(0, 101, 10):
    q = add_errors(p, delta=delta)
    r_all = group_rates(q); r1 = group_rates(q[q["sparse"] == 1]); r0 = group_rates(q[q["sparse"] == 0])
    acc = ((q.pred_alert == q.true_alert).mean())
    curve.append({"delta": delta, "fnr_gap": r1["fnr"] - r0["fnr"], "fnr_sparse": r1["fnr"], "fnr_dense": r0["fnr"],
                  "fpr_sparse": r1["fpr"], "fpr_all": r_all["fpr"], "accuracy": acc})
curve = pd.DataFrame(curve)
display(curve.round(3))
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(curve.delta, curve.fnr_sparse, "o-", c="crimson", label="FNR sparse")
axes[0].plot(curve.delta, curve.fnr_dense, "o-", c="steelblue", label="FNR dense")
axes[0].plot(curve.delta, curve.fpr_sparse, "s--", c="crimson", alpha=.6, label="false-alarm rate sparse")
axes[0].set(xlabel="threshold reduction δ for sparse areas (µg/m³)", title="Missed alerts vs false alarms"); axes[0].legend()
axes[1].plot(curve.accuracy, curve.fnr_gap.abs(), "o-")
for _, r in curve.iterrows():
    axes[1].annotate(f"δ={int(r.delta)}", (r.accuracy, abs(r.fnr_gap)), fontsize=8)
axes[1].set(xlabel="overall alert accuracy", ylabel="|FNR gap| (sparse − dense)", title="Accuracy vs fairness trade-off")
plt.tight_layout(); savefig(fig, "s3_tradeoff.png"); plt.show()
best_delta = int(curve.loc[curve.fnr_gap.abs().idxmin(), "delta"])
mit = add_errors(p, delta=best_delta)
mit_gap = {m: gap_bootstrap(mit, m) for m in ["fnr", "fpr"]}
print("δ that closes the FNR gap:", best_delta, mit_gap)

# %%
save_json({
    "groups": {"sparse": list(real_sparse), "dense": [s for s in STATIONS if s not in real_sparse]},
    "per_station": per_station[["mae", "nmae", "fnr", "mean_pm", "nn_km", "sparse"]].round(4).to_dict(orient="index"),
    "spearman_nn_mae": {"rho": float(rho_mae.statistic), "p": float(rho_mae.pvalue)},
    "spearman_nn_nmae": {"rho": float(rho_nmae.statistic), "p": float(rho_nmae.pvalue)},
    "gaps_gbm": metrics, "gaps_idw": metrics_idw, "gaps_across_seeds": seed_gaps,
    "permutation": {"mae_gap": float(obs.mae_gap), "p_mae": float(p_mae), "fnr_gap": float(obs.fnr_gap), "p_fnr": float(p_fnr),
                    "rank_mae": int((perm.mae_gap > obs.mae_gap).sum()) + 1, "n_groups": int(len(perm))},
    "intersectional": cells, "intersectional_gap_heating": inter_gap,
    "proxy_auc": pa.round(4).to_dict(), "proxy": PROXY,
    "alert_model_gap": alert_gap, "alert_model_gap_seeds": alert_gap_seeds,
    "mitigation_curve": curve.round(4).to_dict(orient="list"), "mitigation_best_delta": best_delta, "mitigation_gap": mit_gap,
}, "stage3.json")
print("saved")
