# %% [markdown]
# # Green Pulse — Stage 2: VAE vs WGAN-GP for rare smog episodes
#
# **Question.** Severe smog days are rare (12.7 % of station-days exceed 150 µg/m³ the next day,
# 3.4 % exceed 250). Can a generative model produce realistic extra *episodes*, and do they help a
# next-day alert model more than simple SMOTE oversampling?
#
# Each record = one station-day: today's pollutants (log), weather, night/afternoon PM2.5 ratio and
# **tomorrow's PM2.5** (the alert target). 14 dimensions, standardised. Month is not generated
# (it is discrete and makes the synthetic data trivially detectable); season is carried by weather.
#
# Protocol (every seed 0..4):
# - training period 2013-03 .. 2016-02; a random 20 % of it is held out **only** for the privacy check;
# - generators and the alert classifiers are trained on the remaining 80 %;
# - the alert model is evaluated on the real test year 2016-03 .. 2017-02.

# %%
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, torch
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

from greenpulse.data import build_all, model_frame, temporal_split
from greenpulse.generative import (GEN_COLS, X_COLS, to_gen_space, fit_scaler, train_vae, vae_sample, vae_stats,
                                   train_wgan_gp, gan_sample, postprocess, label_from_gen, c2st_auc,
                                   marginal_wasserstein, corr_gap, knn_precision_recall, regime_coverage, dcr,
                                   alert_clf, eval_alert)
from greenpulse.utils import savefig, save_json, mean_sd, SEEDS, set_seed

sns.set_theme(style="whitegrid")
sd, cd = build_all()
md = model_frame(sd)
train_all, test = temporal_split(md)
G_all, G_test = to_gen_space(train_all), to_gen_space(test)
scaler = fit_scaler(G_all)
X_all, X_test = scaler.transform(G_all.values), scaler.transform(G_test.values)
y_test = label_from_gen(G_test)
print(X_all.shape, X_test.shape, "test alert rate", y_test.mean().round(3))

# %% [markdown]
# ## 1. β-sweep for the VAE (5 seeds each)
# β weights the KL term. Small β → sharp reconstructions but a latent space that is not
# Gaussian (samples from the prior are off-distribution). Large β → posterior collapse: few
# active latent units, blurry "average day" samples.

# %%
BETAS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
rng0 = np.random.default_rng(0)
idx = rng0.permutation(len(X_all)); cut = int(0.8 * len(X_all))
X_sweep = X_all[idx[:cut]]
rows = []
t0 = time.time()
for beta in BETAS:
    for s in SEEDS:
        m, _ = train_vae(X_sweep, beta=beta, epochs=80, seed=s)
        st = vae_stats(m, X_sweep)
        S = postprocess(vae_sample(m, len(X_sweep), seed=s), scaler)
        p, r = knn_precision_recall(X_sweep, S, seed=s)
        rows.append({"beta": beta, "seed": s, **st, "c2st": c2st_auc(X_sweep, S, seed=s), "precision": p, "recall": r,
                     "alert_share": label_from_gen(scaler.inverse_transform(S)).mean()})
beta_df = pd.DataFrame(rows)
beta_sum = beta_df.groupby("beta").agg(["mean", "std"]).drop(columns="seed")
print(f"sweep took {time.time()-t0:.0f}s")
display(beta_sum.round(3))
fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
for ax, col in zip(axes, ["recon_mse", "active_units", "c2st", "recall"]):
    ax.errorbar(BETAS, beta_sum[(col, "mean")], yerr=beta_sum[(col, "std")], marker="o", capsize=3)
    ax.set(xscale="log", xlabel="β", title=col)
axes[2].axhline(0.5, ls=":", c="g"); axes[2].set_title("C2ST AUC (0.5 = indistinguishable)")
axes[3].set_title("k-NN recall (coverage)")
plt.tight_layout(); savefig(fig, "s2_beta_sweep.png"); plt.show()
BEST_BETA = float(beta_sum[("c2st", "mean")].idxmin())
print("β with best (lowest) C2ST:", BEST_BETA)

# %% [markdown]
# ## 2. Main experiment: VAE (best β) vs WGAN-GP, 5 seeds
# Metrics on synthetic vs real training rows:
# - **C2ST AUC** (main quantitative quality metric): a gradient-boosting classifier tries to tell real
#   from synthetic; 0.5 = indistinguishable.
# - mean marginal Wasserstein distance, mean absolute correlation-matrix error;
# - **mode-collapse test**: k-NN *recall* (share of real points covered by the synthetic manifold),
#   regime coverage (Jensen–Shannon divergence of K-Means regime shares) and the share of synthetic
#   *alert* days vs the real 12.7 %;
# - **TSTR**: train the alert classifier only on synthetic rows (labels from synthetic tomorrow-PM2.5),
#   test on the real test year; compare with TRTR (train real, test real);
# - **privacy**: distance to closest training record (DCR) for synthetic rows vs for the 20 % real
#   hold-out that the generator never saw.

# %%
N_TARGET_RATIO = 0.43  # minority / majority after oversampling (≈ 30 % alerts)
res, aug_rows, cov_rows = [], [], []
keep = {}
t0 = time.time()
for s in SEEDS:
    set_seed(s)
    rng = np.random.default_rng(s)
    perm = rng.permutation(len(X_all)); cut = int(0.8 * len(X_all))
    X_tr, X_ho = X_all[perm[:cut]], X_all[perm[cut:]]
    y_tr = label_from_gen(scaler.inverse_transform(X_tr))
    vae, vh = train_vae(X_tr, beta=BEST_BETA, epochs=80, seed=s)
    gan, gh = train_wgan_gp(X_tr, steps=2000, seed=s)
    S = {"VAE": postprocess(vae_sample(vae, len(X_tr), seed=s), scaler),
         "WGAN-GP": postprocess(gan_sample(gan, len(X_tr), seed=s), scaler)}
    d_ho = dcr(X_tr, X_ho)
    for name, Sx in S.items():
        p, r = knn_precision_recall(X_tr, Sx, seed=s)
        pr_, ps_, js = regime_coverage(X_tr, Sx, seed=s)
        d_syn = dcr(X_tr, Sx)
        ys = label_from_gen(scaler.inverse_transform(Sx))
        tstr = eval_alert(alert_clf(s).fit(Sx[:, :-1], ys), X_test[:, :-1], y_test) if ys.sum() > 10 else {}
        res.append({"model": name, "seed": s, "c2st": c2st_auc(X_tr, Sx, seed=s),
                    "wasserstein": marginal_wasserstein(X_tr, Sx), "corr_err": corr_gap(X_tr, Sx),
                    "precision": p, "recall": r, "regime_js": js, "alert_share": ys.mean(),
                    "severe_share": (np.expm1(scaler.inverse_transform(Sx)[:, -1]) > 250).mean(),
                    "tstr_pr_auc": tstr.get("pr_auc", np.nan), "tstr_roc_auc": tstr.get("roc_auc", np.nan),
                    "dcr_syn_median": float(np.median(d_syn)), "dcr_holdout_median": float(np.median(d_ho)),
                    "share_closer_than_p5_holdout": float((d_syn < np.quantile(d_ho, 0.05)).mean()),
                    "exact_copies": int((d_syn < 1e-6).sum())})
        cov_rows.append({"model": name, "seed": s, **{f"real_r{i}": v for i, v in enumerate(pr_)},
                         **{f"syn_r{i}": v for i, v in enumerate(ps_)}})
    # TRTR reference
    trtr = eval_alert(alert_clf(s).fit(X_tr[:, :-1], y_tr), X_test[:, :-1], y_test)
    res.append({"model": "Real (TRTR)", "seed": s, "tstr_pr_auc": trtr["pr_auc"], "tstr_roc_auc": trtr["roc_auc"],
                "alert_share": y_tr.mean(), "dcr_holdout_median": float(np.median(d_ho))})

    # ---- augmentation: does synthetic minority data help the alert model? ----
    n_min, n_maj = int(y_tr.sum()), int((1 - y_tr).sum())
    n_add = int(N_TARGET_RATIO * n_maj) - n_min
    variants = {"Real only": (X_tr[:, :-1], y_tr)}
    Xs, ys_ = SMOTE(sampling_strategy=N_TARGET_RATIO, random_state=s).fit_resample(X_tr[:, :-1], y_tr)
    variants["Real + SMOTE"] = (Xs, ys_)
    for name, sampler in [("VAE", lambda n: vae_sample(vae, n, seed=s + 100)),
                          ("WGAN-GP", lambda n: gan_sample(gan, n, seed=s + 100))]:
        pool = postprocess(sampler(60 * n_add // 4), scaler)
        pool = pool[label_from_gen(scaler.inverse_transform(pool)) == 1][:n_add]
        variants[f"Real + {name} alerts"] = (np.vstack([X_tr[:, :-1], pool[:, :-1]]), np.r_[y_tr, np.ones(len(pool))])
        keep.setdefault(f"n_{name}_added", []).append(len(pool))
    for vname, (Xv, yv) in variants.items():
        aug_rows.append({"variant": vname, "seed": s, **eval_alert(alert_clf(s).fit(Xv, yv), X_test[:, :-1], y_test)})
    if s == 0:
        keep.update(vae=vae, gan=gan, gh=gh, vh=vh, X_tr=X_tr, S=S)
print(f"main experiment took {time.time()-t0:.0f}s")
res_df = pd.DataFrame(res); aug_df = pd.DataFrame(aug_rows)
main = res_df.groupby("model").agg(["mean", "std"]).drop(columns="seed")
display(main.T.round(3))

# %% [markdown]
# ### Training curves (seed 0)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
keep["vh"].plot(x="epoch", y=["rec", "kl"], ax=axes[0], title=f"VAE (β={BEST_BETA}) loss terms")
keep["gh"].plot(x="step", y="wasserstein_est", ax=axes[1], title="WGAN-GP critic Wasserstein estimate")
plt.tight_layout(); savefig(fig, "s2_training.png"); plt.show()

# %% [markdown]
# ## 3. Mode-collapse test, visually: marginals, and the smog tail

# %%
X_tr0, S0 = keep["X_tr"], keep["S"]
raw = {"Real": scaler.inverse_transform(X_tr0), **{k: scaler.inverse_transform(v) for k, v in S0.items()}}
show = ["log_PM2.5", "log_CO", "TEMP", "DEWP", "WSPM", "log_pm25_next"]
fig, axes = plt.subplots(1, len(show), figsize=(20, 3.2))
for ax, c in zip(axes, show):
    j = GEN_COLS.index(c)
    for k, v in raw.items():
        sns.kdeplot(v[:, j], ax=ax, label=k, fill=k == "Real", alpha=.3 if k == "Real" else 1)
    ax.set_title(c)
axes[0].legend()
plt.tight_layout(); savefig(fig, "s2_marginals.png"); plt.show()

pca = PCA(2).fit(X_tr0)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, sharey=True)
for ax, (k, v) in zip(axes, [("Real", X_tr0)] + list(S0.items())):
    Z = pca.transform(v[:4000])
    ax.scatter(Z[:, 0], Z[:, 1], s=3, c=v[:4000, -1], cmap="magma", vmin=-2.5, vmax=2.5)
    ax.set_title(f"{k} (PCA of real; colour = tomorrow PM2.5)")
plt.tight_layout(); savefig(fig, "s2_pca_real_vs_synth.png"); plt.show()

cov = pd.DataFrame(cov_rows).groupby("model").mean().drop(columns="seed")
display(cov.round(3))

# %% [markdown]
# ## 4. VAE latent space and interpolation (seed 0)

# %%
vae = keep["vae"]
with torch.no_grad():
    mu, _ = vae.encode(torch.tensor(X_tr0, dtype=torch.float32))
mu = mu.numpy()
Zl = PCA(2).fit_transform(mu)
raw_tr = scaler.inverse_transform(X_tr0)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
a = axes[0].scatter(Zl[:, 0], Zl[:, 1], s=3, c=np.expm1(raw_tr[:, 0]).clip(0, 400), cmap="magma")
plt.colorbar(a, ax=axes[0], label="today PM2.5"); axes[0].set_title("VAE latent means (PCA) — PM2.5")
b = axes[1].scatter(Zl[:, 0], Zl[:, 1], s=3, c=raw_tr[:, GEN_COLS.index("TEMP")], cmap="coolwarm")
plt.colorbar(b, ax=axes[1], label="TEMP °C"); axes[1].set_title("VAE latent means (PCA) — temperature")
plt.tight_layout(); savefig(fig, "s2_latent.png"); plt.show()

pm = np.expm1(raw_tr[:, 0])
clean_i = int(np.argmin(np.abs(pm - np.quantile(pm, 0.05)) + 10 * (raw_tr[:, GEN_COLS.index("TEMP")] > 10)))
smog_i = int(np.argmin(np.abs(pm - np.quantile(pm, 0.97)) + 10 * (raw_tr[:, GEN_COLS.index("TEMP")] > 10)))
alphas = np.linspace(0, 1, 9)
with torch.no_grad():
    zs = torch.tensor(np.array([(1 - a) * mu[clean_i] + a * mu[smog_i] for a in alphas]), dtype=torch.float32)
    path = scaler.inverse_transform(vae.dec(zs).numpy().astype(float))
interp = pd.DataFrame({"alpha": alphas, "PM2.5": np.expm1(path[:, 0]), "CO": np.expm1(path[:, 4]),
                       "WSPM": path[:, GEN_COLS.index("WSPM")], "DEWP": path[:, GEN_COLS.index("DEWP")],
                       "PM2.5 tomorrow": np.expm1(path[:, -1])})
display(interp.round(1))
fig, ax = plt.subplots(figsize=(8, 3.5))
for c in ["PM2.5", "PM2.5 tomorrow"]:
    ax.plot(alphas, interp[c], marker="o", label=c)
ax2 = ax.twinx(); ax2.plot(alphas, interp["WSPM"], c="g", ls="--", label="wind"); ax2.set_ylabel("wind m/s", color="g")
ax.set(xlabel="interpolation α (0 = clean winter day, 1 = winter smog day)", ylabel="µg/m³",
       title="Latent interpolation: clean → smog"); ax.legend(loc="upper left")
savefig(fig, "s2_interpolation.png"); plt.show()

# %% [markdown]
# ## 5. Does synthetic data help the alert model? (5 seeds, real test year)

# %%
aug = aug_df.groupby("variant").agg(["mean", "std"]).drop(columns="seed")
order = ["Real only", "Real + SMOTE", "Real + VAE alerts", "Real + WGAN-GP alerts"]
aug = aug.loc[order]
display(aug.round(3))
base = aug_df[aug_df.variant == "Real only"].set_index("seed")
deltas = {}
for v in order[1:]:
    d = aug_df[aug_df.variant == v].set_index("seed")
    deltas[v] = {m: mean_sd(d[m] - base[m]) for m in ["pr_auc", "recall", "f1"]}
display(pd.DataFrame({v: {m: f"{x['mean']:+.3f} ± {x['sd']:.3f}" for m, x in d.items()} for v, d in deltas.items()}))
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
for ax, m in zip(axes, ["pr_auc", "recall", "f1"]):
    ax.bar(range(4), aug[(m, "mean")], yerr=aug[(m, "std")], capsize=4, color=["grey", "C0", "C1", "C2"])
    ax.set_xticks(range(4)); ax.set_xticklabels(["Real", "+SMOTE", "+VAE", "+GAN"]); ax.set_title(m)
    ax.set_ylim(aug[(m, "mean")].min() * 0.85, aug[(m, "mean")].max() * 1.08)
plt.tight_layout(); savefig(fig, "s2_augmentation.png"); plt.show()

# %% [markdown]
# **Reading the result.** Oversampling of any kind mainly moves the operating point: it raises
# recall of alerts at the default 0.5 threshold and lowers precision. The threshold-free PR-AUC is the
# honest test of whether the *ranking* improved — compare its change with its seed-to-seed standard
# deviation before claiming a gain. See the report for the interpretation.

# %%
def ms(df, col):
    return {m: mean_sd(df[df.model == m][col].dropna()) for m in df.model.unique() if df[df.model == m][col].notna().any()}

save_json({
    "best_beta": BEST_BETA,
    "beta_sweep": {str(b): {c: {"mean": float(beta_sum.loc[b, (c, "mean")]), "sd": float(beta_sum.loc[b, (c, "std")])}
                            for c in ["recon_mse", "kl", "active_units", "c2st", "precision", "recall", "alert_share"]}
                   for b in BETAS},
    "generators": {c: ms(res_df, c) for c in ["c2st", "wasserstein", "corr_err", "precision", "recall", "regime_js",
                                              "alert_share", "severe_share", "tstr_pr_auc", "tstr_roc_auc",
                                              "dcr_syn_median", "dcr_holdout_median", "share_closer_than_p5_holdout",
                                              "exact_copies"]},
    "regime_coverage_seed_mean": cov.round(4).to_dict(orient="index"),
    "augmentation": {v: {m: {"mean": float(aug.loc[v, (m, "mean")]), "sd": float(aug.loc[v, (m, "std")])}
                         for m in ["roc_auc", "pr_auc", "recall", "precision", "f1"]} for v in order},
    "augmentation_delta_vs_real": deltas,
    "n_synthetic_added": {k: mean_sd(v) for k, v in keep.items() if k.startswith("n_")},
    "test_alert_rate": float(y_test.mean()),
    "interpolation": interp.round(2).to_dict(orient="list"),
}, "stage2.json")
print("saved")
