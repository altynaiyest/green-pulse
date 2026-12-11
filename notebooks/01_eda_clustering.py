# %% [markdown]
# # Green Pulse — Stage 1: EDA, pollution regimes, and a null-model trap
#
# **Question.** Do Beijing's days fall into a small number of distinct *pollution regimes*
# (e.g. heating-season smog, clean windy days, humid summer days)? Nobody gives us labels,
# so the data must decide how many regimes exist — and we must check that the answer is
# not an artefact of the algorithm.
#
# Data: Beijing Multi-Site Air-Quality (UCI #501), 12 stations, hourly, 2013-03 .. 2017-02.

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
import umap

from greenpulse.data import build_all, load_hourly, station_density_table, STATION_COORDS, ALERT_THRESHOLD
from greenpulse.clustering import (regime_features, scale, k_selection, bootstrap_stability,
                                   null_datasets, fit_labels, CLUSTER_FEATURES)
from greenpulse.utils import savefig, save_json, mean_sd, SEEDS, set_seed

set_seed(0)
sns.set_theme(style="whitegrid", context="notebook")
sd, cd = build_all()
print(sd.shape, cd.shape)

# %% [markdown]
# ## 1. EDA
# ### 1.1 Missing data (hourly, before cleaning)

# %%
h = load_hourly()
miss = h.groupby("station")[["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "WSPM"]].apply(lambda g: g.isna().mean() * 100)
display(miss.round(2))
print("Overall PM2.5 missing (%):", round(h["PM2.5"].isna().mean() * 100, 2))

# %% [markdown]
# Gaps of up to 6 hours are linearly interpolated per station; a station-day is kept only if
# at least 18 hourly PM2.5 values exist. Result: 17,416 station-days and 1,461 city-days.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sd["PM2.5"].clip(upper=500).hist(bins=80, ax=axes[0])
axes[0].axvline(ALERT_THRESHOLD, color="r", ls="--", label="alert (150)")
axes[0].set(title="Daily PM2.5 per station-day", xlabel="µg/m³"); axes[0].legend()
m = sd.groupby(sd["date"].dt.month)["PM2.5"].agg(["mean", lambda x: (x > ALERT_THRESHOLD).mean() * 100])
m.columns = ["mean", "alert_%"]
m["mean"].plot(ax=axes[1], marker="o", title="Seasonality: mean daily PM2.5 by month")
ax2 = axes[1].twinx(); m["alert_%"].plot(ax=ax2, color="r", marker="s"); ax2.set_ylabel("% alert days", color="r")
corr = cd[["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "WSPM", "night_noon_ratio"]].corr()
sns.heatmap(corr, cmap="RdBu_r", center=0, ax=axes[2], cbar=False, annot=False)
axes[2].set_title("City-day correlations")
plt.tight_layout(); savefig(fig, "s1_eda.png"); plt.show()

# %%
dens = station_density_table()
st = sd.groupby("station").agg(pm25=("PM2.5", "mean"), alert=("PM2.5", lambda x: (x > 150).mean() * 100), days=("date", "count"))
st = st.join(dens)
display(st.round(2))
fig, ax = plt.subplots(figsize=(6, 5))
for s, (lat, lon) in STATION_COORDS.items():
    c = "crimson" if dens.loc[s, "sparse"] else "steelblue"
    ax.scatter(lon, lat, s=st.loc[s, "pm25"] * 3, color=c, alpha=.7)
    ax.annotate(s, (lon, lat), fontsize=8, xytext=(3, 3), textcoords="offset points")
ax.set(title="Stations (red = sparse: <3 other sensors within 15 km)\nmarker size = mean PM2.5", xlabel="lon", ylabel="lat")
savefig(fig, "s1_stations.png"); plt.show()

# %% [markdown]
# **EDA takeaways.** PM2.5 is heavy-tailed (median ≈ 60, 12.7 % of station-days above the 150 µg/m³
# alert level). Pollution is strongly seasonal — winter heating months have both the highest mean and
# the most alert days. PM2.5, PM10, CO, NO2 and SO2 move together; O3 is anti-correlated with them
# (photochemistry in warm months). Four suburban stations (Changping, Dingling, Huairou, Shunyi) have
# fewer than three neighbours within 15 km — this is the "sparse" group used in Stage 3.
#
# ## 2. Features for regime clustering (city-day level)
# Pollutants are log-transformed (heavy tails), plus the PM2.5/PM10 ratio (low = coarse dust),
# the night/afternoon PM2.5 ratio (high = night-time accumulation under an inversion), and weather.
# All 13 features are standardised.

# %%
F = regime_features(cd)
X, scaler = scale(F)
print(X.shape)

# %% [markdown]
# ## 3. Choosing the number of clusters — four criteria, 5 seeds each

# %%
ks = k_selection(X, ks=range(2, 11), seeds=SEEDS)
agg = ks.groupby("k").agg(["mean", "std"]).drop(columns="seed")
display(agg.round(3))
fig, axes = plt.subplots(1, 4, figsize=(18, 3.5))
for ax, (col, better) in zip(axes, [("silhouette", "higher"), ("davies_bouldin", "lower"),
                                     ("calinski_harabasz", "higher"), ("gmm_bic", "lower")]):
    ax.errorbar(agg.index, agg[(col, "mean")], yerr=agg[(col, "std")], marker="o", capsize=3)
    ax.set(title=f"{col} ({better} is better)", xlabel="k")
plt.tight_layout(); savefig(fig, "s1_k_selection.png"); plt.show()

best = {"silhouette": int(agg[("silhouette", "mean")].idxmax()),
        "davies_bouldin": int(agg[("davies_bouldin", "mean")].idxmin()),
        "calinski_harabasz": int(agg[("calinski_harabasz", "mean")].idxmax()),
        "gmm_bic": int(agg[("gmm_bic", "mean")].idxmin())}
print("best k per criterion:", best)

# %% [markdown]
# Silhouette, Davies–Bouldin and Calinski–Harabasz all pick **k = 3**. GMM-BIC keeps falling
# with k, which is typical for BIC on ~1,400 points with full covariances: it rewards
# describing the density shape more finely, not separating well-defined groups. We use **k = 3**
# (majority of criteria, and the most stable — see below).
#
# ## 4. Two clustering methods: K-Means and Gaussian Mixture

# %%
K = 3
km_runs = [KMeans(K, n_init=10, random_state=s).fit(X) for s in SEEDS]
gm_runs = [GaussianMixture(K, covariance_type="full", n_init=3, random_state=s).fit(X) for s in SEEDS]
lab_km = km_runs[0].labels_
lab_gm = gm_runs[0].predict(X)
sil_km = [silhouette_score(X, m.labels_) for m in km_runs]
sil_gm = [silhouette_score(X, m.predict(X)) for m in gm_runs]
ari_km_gm = [adjusted_rand_score(a.labels_, b.predict(X)) for a, b in zip(km_runs, gm_runs)]
print("silhouette KMeans", mean_sd(sil_km)); print("silhouette GMM", mean_sd(sil_gm))
print("ARI(KMeans, GMM)", mean_sd(ari_km_gm))

# %% [markdown]
# ## 5. Stability: 20 bootstrap resamples (Adjusted Rand Index)

# %%
stab = {}
for k in range(2, 7):
    stab[k] = {"kmeans": bootstrap_stability(X, k, "kmeans", n_boot=20, seed=0),
               "gmm": bootstrap_stability(X, k, "gmm", n_boot=20, seed=0)}
stab_df = pd.DataFrame({(k, m): v for k, d in stab.items() for m, v in d.items()})
summary = stab_df.agg(["mean", "std", "min"]).T.round(3)
display(summary)
fig, ax = plt.subplots(figsize=(9, 3.5))
data = [stab[k][m] for k in stab for m in ("kmeans", "gmm")]
ax.boxplot(data, tick_labels=[f"k={k}\n{m}" for k in stab for m in ("KM", "GMM")])
ax.set(title="Bootstrap stability (20 resamples): ARI vs reference clustering", ylabel="ARI")
savefig(fig, "s1_stability.png"); plt.show()

# %% [markdown]
# K-Means at k = 3 is very stable (mean ARI ≈ 0.96 over 20 resamples). The GMM at k = 3 is much
# less stable (ARI ≈ 0.6 with large spread) and agrees only moderately with K-Means: with full
# covariances it sometimes splits the large "warm" group instead of separating the smog days.
# This is a real weakness of the GMM here, so the regime labels used later come from K-Means.
#
# ## 6. Two dimensionality-reduction methods: PCA and UMAP (+ t-SNE for comparison)

# %%
pca = PCA(n_components=2, random_state=0).fit(X)
Zp = pca.transform(X)
Zu = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(X)
Zt = TSNE(perplexity=30, random_state=0, init="pca").fit_transform(X)
print("PCA explained variance (2 comps):", pca.explained_variance_ratio_.round(3), pca.explained_variance_ratio_.sum().round(3))
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for j, (Z, name) in enumerate([(Zp, "PCA"), (Zu, "UMAP"), (Zt, "t-SNE")]):
    axes[0, j].scatter(Z[:, 0], Z[:, 1], c=lab_km, cmap="tab10", s=6)
    axes[0, j].set_title(f"{name} — coloured by K-Means regime")
    sc = axes[1, j].scatter(Z[:, 0], Z[:, 1], c=np.log1p(cd["PM2.5"]), cmap="magma", s=6)
    axes[1, j].set_title(f"{name} — coloured by log PM2.5")
plt.tight_layout(); savefig(fig, "s1_embeddings.png"); plt.show()
loadings = pd.DataFrame(pca.components_.T, index=CLUSTER_FEATURES, columns=["PC1", "PC2"]).round(2)
display(loadings)

# %% [markdown]
# PCA keeps global geometry (distances are meaningful, ~66 % variance in 2D); PC1 is a
# "pollution load" axis and PC2 a "temperature/season" axis. UMAP and t-SNE separate the regimes
# more visibly, but **their distances between groups are not interpretable**: they preserve local
# neighbourhoods, and the gap sizes depend on hyper-parameters. We only use them as pictures.
#
# ## 7. Plain-language profile of each regime

# %%
prof = cd.assign(regime=lab_km).groupby("regime").agg(
    days=("PM2.5", "size"), PM25=("PM2.5", "mean"), PM10=("PM10", "mean"), SO2=("SO2", "mean"),
    NO2=("NO2", "mean"), CO=("CO", "mean"), O3=("O3", "mean"), TEMP=("TEMP", "mean"),
    DEWP=("DEWP", "mean"), WSPM=("WSPM", "mean"), night_noon=("night_noon_ratio", "median"),
    heating_pct=("heating", lambda x: x.mean() * 100),
    alert_pct=("PM2.5", lambda x: (x > 150).mean() * 100))
display(prof.round(1))
months = pd.crosstab(cd.index.month, lab_km, normalize="columns").round(2)
display(months)


# %%
def name_regime(r):
    if r["heating_pct"] > 50 and r["PM25"] > 100:
        return "Winter stagnant smog (cold, calm, high CO/SO2)"
    if r["heating_pct"] > 50 or (r["WSPM"] == prof["WSPM"].max()):
        return "Clean, dry, windy days"
    return "Warm humid days (ozone season)"


names = {i: name_regime(r) for i, r in prof.iterrows()}
# guarantee unique names
assert len(set(names.values())) == K, names
print(names)
cd_out = cd.assign(regime=lab_km, regime_name=[names[i] for i in lab_km])
cd_out[["regime", "regime_name"]].to_csv("../data/processed/city_regimes.csv")

# %% [markdown]
# ## 8. The trap: null models — when good-looking clusters mean nothing
#
# We build two datasets that, by construction, contain **no clusters**:
# 1. *permuted* — every column shuffled independently (same marginals, no dependence);
# 2. *gaussian* — one multivariate normal with the same mean and covariance as the real data.
#
# Then we run exactly the same pipeline (K-Means, silhouette, bootstrap ARI).

# %%
null_rows = []
for s in SEEDS:
    nulls = null_datasets(X, seed=s)
    for name, Z in [("real", X)] + list(nulls.items()):
        for k in [2, 3, 4]:
            lab = KMeans(k, n_init=10, random_state=s).fit_predict(Z)
            null_rows.append({"data": name, "k": k, "seed": s, "silhouette": silhouette_score(Z, lab)})
null_df = pd.DataFrame(null_rows)
null_sil = null_df.groupby(["data", "k"])["silhouette"].agg(["mean", "std"]).round(3)
display(null_sil)
null_stab = {}
for name, Z in [("real", X)] + list(null_datasets(X, seed=0).items()):
    for k in [2, 3]:
        a = bootstrap_stability(Z, k, "kmeans", n_boot=20, seed=0)
        null_stab[f"{name}_k{k}"] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1))}
display(pd.DataFrame(null_stab).T.round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
g = null_datasets(X, seed=0)["gaussian"]
gp = PCA(2).fit(X).transform(g)
lab_g = KMeans(2, n_init=10, random_state=0).fit_predict(g)
axes[0].scatter(gp[:, 0], gp[:, 1], c=lab_g, cmap="coolwarm", s=5)
axes[0].set_title("Single Gaussian (no clusters!) split by K-Means, k=2")
for name, mk in [("real", "o"), ("gaussian", "s"), ("permuted", "^")]:
    sub = null_df[null_df.data == name].groupby("k")["silhouette"].agg(["mean", "std"])
    axes[1].errorbar(sub.index, sub["mean"], yerr=sub["std"], marker=mk, label=name, capsize=3)
axes[1].set(title="Silhouette: real vs null data", xlabel="k"); axes[1].legend()
ns = pd.DataFrame(null_stab).T
axes[2].bar(ns.index, ns["mean"], yerr=ns["sd"], color=["C0", "C0", "C2", "C2", "C1", "C1"])
axes[2].set(title="Bootstrap ARI: real vs null", ylabel="ARI"); axes[2].tick_params(axis="x", rotation=45)
plt.tight_layout(); savefig(fig, "s1_null_model.png"); plt.show()

# %% [markdown]
# **What the trap shows.** On a *single* Gaussian blob, K-Means with k = 2 still produces a
# silhouette of ≈ 0.21 and a bootstrap ARI close to 0.9: a clean, *stable* split of data that has
# no groups at all (K-Means simply cuts an elongated cloud along its longest axis). So neither a
# "decent" silhouette nor high stability alone proves that clusters are real.
# The evidence we accept is the **gap to the null**: at k = 3 the real data's silhouette is well
# above both null models, and the regimes have distinct physical meaning (heating, wind, humidity,
# night-time accumulation) that the null data cannot reproduce. The regimes should be read as
# *dense regions on a continuum* (PCA shows a continuous cloud), not as fully separated islands.

# %%
save_json({
    "n_city_days": int(len(cd)), "n_station_days": int(len(sd)),
    "alert_rate_station_days": float((sd["PM2.5"] > 150).mean()),
    "k_selection": {c: {int(k): {"mean": float(agg.loc[k, (c, "mean")]), "sd": float(agg.loc[k, (c, "std")])}
                        for k in agg.index} for c in ["silhouette", "davies_bouldin", "calinski_harabasz", "gmm_bic"]},
    "best_k": best, "chosen_k": K,
    "silhouette_kmeans": mean_sd(sil_km), "silhouette_gmm": mean_sd(sil_gm), "ari_kmeans_vs_gmm": mean_sd(ari_km_gm),
    "bootstrap_ari": {f"k{k}_{m}": {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min())}
                      for k, d in stab.items() for m, v in d.items()},
    "pca_var_2d": float(pca.explained_variance_ratio_.sum()),
    "profiles": prof.round(2).assign(name=[names[i] for i in prof.index]).to_dict(orient="index"),
    "null_silhouette": {f"{d}_k{k}": {"mean": float(r["mean"]), "sd": float(r["std"])} for (d, k), r in null_sil.iterrows()},
    "null_stability": null_stab,
}, "stage1.json")
print("saved")
