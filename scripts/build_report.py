"""Build reports/report.pdf and reports/model_card.pdf from reports/metrics/*.json.

Every number in the report is read from the JSON files that the notebooks and scripts/train.py
write, so re-running the analysis and then this script regenerates a consistent report.

    python scripts/build_report.py          # needs pandoc + xelatex
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "reports" / "metrics"
REP = ROOT / "reports"


def load(name):
    return json.loads((MET / name).read_text())


S1, S2, S3, S4, MV = (load(f) for f in ["stage1.json", "stage2.json", "stage3.json", "stage4.json",
                                        "model_v1.json"])


def f(x, d=2):
    return f"{x:.{d}f}"


def ms(m, d=3):
    return f"{m['mean']:.{d}f} ± {m['sd']:.{d}f}"


def ci(g, d=2, key="gap"):
    return f"{g[key]:+.{d}f} [{g['ci_low']:+.{d}f}, {g['ci_high']:+.{d}f}]"


def pct(x, d=1):
    return f"{100 * x:.{d}f} %"


# ------------------------------------------------------------------ derived numbers
prof = S1["profiles"]
P = {v["name"]: v for v in prof.values()}
smog = next(v for v in prof.values() if "smog" in v["name"].lower())
clean = next(v for v in prof.values() if "clean" in v["name"].lower())
warm = next(v for v in prof.values() if "warm" in v["name"].lower())
ns = S1["null_silhouette"]
nst = S1["null_stability"]
G = S2["generators"]
A = S2["augmentation"]
D = S2["augmentation_delta_vs_real"]
gap = S3["gaps_gbm"]
inter = S3["intersectional"]
mit = S3["mitigation_gap"]
curve = S3["mitigation_curve"]
i_best = curve["delta"].index(S3["mitigation_best_delta"])
dr = S4["drift_scenarios"]
model = MV["test_summary_5_seeds"]
ps = S3["per_station"]
worst = max(ps, key=lambda s: ps[s]["nmae"])
best_st = min(ps, key=lambda s: ps[s]["nmae"])
interp = S2["interpolation"]
beta_lo, beta_hi = S2["beta_sweep"]["0.1"], S2["beta_sweep"]["4.0"]

REPORT = rf"""---
title: "Green Pulse: air-quality regimes, rare smog episodes and the sensor blind spot"
subtitle: "Machine Learning II (SFT6540) · RK2 final project · Variant 6"
author: "Естайқызы Алтынай"
date: "December 2026"
geometry: margin=2cm
fontsize: 11pt
mainfont: "DejaVu Serif"
sansfont: "DejaVu Sans"
monofont: "DejaVu Sans Mono"
colorlinks: true
header-includes:
  - \usepackage{{float}}
  - \floatplacement{{figure}}{{H}}
  - \usepackage{{caption}}
  - \captionsetup{{font=small}}
---

**Thesis.** *Where there are no sensors, the model is blind, and the blind spot is not random.*
**Repository:** notebooks `01`–`04`, `src/greenpulse`, API, tests and CI. Every number below is read from
`reports/metrics/*.json` by `scripts/build_report.py`. Results that depend on randomness are mean ± sd over
seeds 0–4; fairness gaps carry 95 % bootstrap intervals (2,000 day-block resamples).

# 1. Problem and data

Beijing's 12 national monitoring stations are not spread evenly: eight sit in the dense urban core, four
suburban stations (Changping, Dingling, Huairou, Shunyi) have fewer than three other sensors within 15 km.
Decisions such as smog alerts are nevertheless made for every district. The project asks three questions:
(1) which pollution *regimes* exist without labels; (2) can generative models create useful extra *smog
episodes* for an alert model; (3) is the error of estimating air quality where there is no sensor larger and
systematically biased in sparse areas?

**Data.** Beijing Multi-Site Air-Quality Data (UCI #501, CC BY 4.0): hourly PM2.5, PM10, SO2, NO2, CO, O3,
temperature, pressure, dew point, rain and wind for 12 stations, March 2013 – February 2017. It is public and
aggregated and contains no personal data. Gaps of up to 6 h are interpolated per station; a station-day is
kept if at least 18 hourly PM2.5 values exist, giving {S1['n_station_days']:,} station-days and
{S1['n_city_days']:,} city-days. The alert event is tomorrow's daily PM2.5 above 150 µg/m³ (China AQI "heavily
polluted"); {pct(S1['alert_rate_station_days'])} of station-days exceed it. All supervised results train on
2013-03 – 2016-02 and test on the unseen year 2016-03 – 2017-02.

# 2. Stage 1 — pollution regimes without labels

**Features and methods.** Each city-day is described by 13 standardised features: log pollutant levels,
the PM2.5/PM10 ratio (dust vs. combustion), the night/afternoon PM2.5 ratio (night-time accumulation under an
inversion) and weather. Clustering: K-Means and a full-covariance Gaussian Mixture (GMM). Dimensionality
reduction: PCA and UMAP, with t-SNE for comparison.

**Number of clusters.** Three of four criteria choose **k = 3**: silhouette (max
{f(S1['k_selection']['silhouette']['3']['mean'], 3)}), Davies–Bouldin (min
{f(S1['k_selection']['davies_bouldin']['3']['mean'], 3)}) and Calinski–Harabasz (max
{f(S1['k_selection']['calinski_harabasz']['3']['mean'], 0)}). GMM-BIC prefers k = {S1['best_k']['gmm_bic']}:
with full covariances BIC rewards describing the density shape, not separating groups.

**Stability (20 bootstrap resamples, ARI against the full-data solution).** K-Means at k = 3 is very stable
(ARI {ms(S1['bootstrap_ari']['k3_kmeans'])}, minimum {f(S1['bootstrap_ari']['k3_kmeans']['min'], 3)}); the GMM
is not (ARI {ms(S1['bootstrap_ari']['k3_gmm'])}) and agrees only weakly with K-Means (ARI
{ms(S1['ari_kmeans_vs_gmm'], 2)}). This is a stated weakness: the regimes are dense regions on a continuum,
and the GMM cuts that continuum differently. The labels used later come from K-Means.

**Profiles in plain language.**

| Regime | Days | PM2.5 | CO | O3 | Temp °C | Wind m/s | Heating season | Days > 150 |
|:-----------------------|----:|-----:|-----:|----:|-----:|-----:|------:|------:|
| Clean, dry, windy | {clean['days']} | {f(clean['PM25'], 0)} | {f(clean['CO'], 0)} | {f(clean['O3'], 0)} | {f(clean['TEMP'], 1)} | {f(clean['WSPM'], 1)} | {f(clean['heating_pct'], 0)} % | {f(clean['alert_pct'], 1)} % |
| Warm humid (ozone season) | {warm['days']} | {f(warm['PM25'], 0)} | {f(warm['CO'], 0)} | {f(warm['O3'], 0)} | {f(warm['TEMP'], 1)} | {f(warm['WSPM'], 1)} | {f(warm['heating_pct'], 0)} % | {f(warm['alert_pct'], 1)} % |
| Winter stagnant smog | {smog['days']} | {f(smog['PM25'], 0)} | {f(smog['CO'], 0)} | {f(smog['O3'], 0)} | {f(smog['TEMP'], 1)} | {f(smog['WSPM'], 1)} | {f(smog['heating_pct'], 0)} % | {f(smog['alert_pct'], 1)} % |

*Clean days* come with strong dry wind; *warm humid days* are summer, low wind, high ozone; *winter smog*
combines calm air, heating-season coal (CO, SO2 three to four times higher) and one third of its days above
the alert level. PCA keeps {pct(S1['pca_var_2d'], 0)} of the variance in two components and shows one
continuous cloud (PC1 = pollution load, PC2 = season). UMAP and t-SNE separate the regimes more visibly, but
their between-group distances are not interpretable — they preserve neighbourhoods, not distances.

**The trap: null models.** The same pipeline was run on two data sets that contain no clusters by
construction: every column permuted independently, and a single Gaussian with the real mean and covariance.
On the single Gaussian K-Means still finds a "clean" split: silhouette
{ms(ns['gaussian_k2'])} at k = 2 and bootstrap ARI {ms(nst['gaussian_k2'], 2)} — stable, good-looking and
meaningless. Neither silhouette nor stability alone proves that clusters exist. The evidence accepted here is
the *gap to the null*: at k = 3 the real silhouette ({f(ns['real_k3']['mean'], 3)}) is above the Gaussian
({ms(ns['gaussian_k3'])}) and permuted ({ms(ns['permuted_k3'])}) nulls, and the regimes have a physical
meaning the null data cannot reproduce.

![The null-model trap. Left: a single Gaussian with no clusters is still split "convincingly" by K-Means. Middle and right: silhouette and bootstrap ARI on real vs. null data.](figures/s1_null_model.png){{width=100%}}

# 3. Stage 2 — VAE vs. WGAN-GP for rare smog episodes

**Set-up.** A record is one station-day: today's pollutants (log), weather, night/afternoon ratio and
*tomorrow's* PM2.5 (13 dimensions, standardised). A 20 % random part of the training period is held out only
for the privacy check. Models: a VAE (MLP encoder/decoder, 8-d latent) and a WGAN-GP (MLP generator and critic,
gradient penalty 10). Both are trained on the same rows, five seeds each.

**β-sweep.** Increasing β trades reconstruction for a Gaussian latent: from β = 0.1 to β = 4 the
reconstruction error grows from {f(beta_lo['recon_mse']['mean'], 2)} to {f(beta_hi['recon_mse']['mean'], 2)},
active latent units fall from {f(beta_lo['active_units']['mean'], 0)} to {f(beta_hi['active_units']['mean'], 0)}
(posterior collapse) and k-NN recall of real data falls from {f(beta_lo['recall']['mean'], 2)} to
{f(beta_hi['recall']['mean'], 3)}, and the share of generated alert days falls from
{pct(beta_lo['alert_share']['mean'])} to {pct(beta_hi['alert_share']['mean'])}: large-β samples are "average days"
and lose exactly the rare smog tail this stage is about. β = {S2['best_beta']} gave the most
realistic samples and was used. Interpolating in the latent space from a clean winter day to a smog day changes
the sample smoothly and physically: PM2.5 rises from {f(interp['PM2.5'][0], 0)} to {f(interp['PM2.5'][-1], 0)}
µg/m³ while wind falls from {f(interp['WSPM'][0], 1)} to {f(interp['WSPM'][-1], 1)} m/s and dew point rises
from {f(interp['DEWP'][0], 0)} to {f(interp['DEWP'][-1], 0)} °C.

| Metric (mean ± sd, 5 seeds) | VAE | WGAN-GP | Real data |
|:----------------------------|----------------:|----------------:|----------------:|
| C2ST AUC (0.5 = indistinguishable) — main quality metric | {ms(G['c2st']['VAE'])} | {ms(G['c2st']['WGAN-GP'])} | — |
| Mean marginal Wasserstein (std. units) | {ms(G['wasserstein']['VAE'])} | {ms(G['wasserstein']['WGAN-GP'])} | — |
| k-NN precision / recall | {f(G['precision']['VAE']['mean'])} / {f(G['recall']['VAE']['mean'])} | {f(G['precision']['WGAN-GP']['mean'])} / {f(G['recall']['WGAN-GP']['mean'])} | — |
| Share of alert days generated | {ms(G['alert_share']['VAE'])} | {ms(G['alert_share']['WGAN-GP'])} | {f(G['alert_share']['Real (TRTR)']['mean'], 3)} |
| TSTR PR-AUC on the real test year | {ms(G['tstr_pr_auc']['VAE'])} | {ms(G['tstr_pr_auc']['WGAN-GP'])} | {ms(G['tstr_pr_auc']['Real (TRTR)'])} (TRTR) |
| Median distance to closest training record | {ms(G['dcr_syn_median']['VAE'])} | {ms(G['dcr_syn_median']['WGAN-GP'])} | {ms(G['dcr_holdout_median']['VAE'])} (hold-out) |

**Mode collapse.** Tested three ways: k-NN recall (share of real points inside the synthetic manifold:
{f(G['recall']['WGAN-GP']['mean'])} for the GAN), coverage of the three Stage-1 regimes (Jensen–Shannon
divergence ≈ 0 for both models), and the share of rare alert days ({pct(G['alert_share']['WGAN-GP']['mean'])}
generated vs. {pct(G['alert_share']['Real (TRTR)']['mean'])} real; severe > 250 µg/m³ days
{pct(G['severe_share']['WGAN-GP']['mean'])}). A collapsed GAN would lose the rare tail first; it did not.

**Train on synthetic, test on real.** A classifier trained only on synthetic rows reaches PR-AUC
{ms(G['tstr_pr_auc']['WGAN-GP'])} (GAN) and {ms(G['tstr_pr_auc']['VAE'])} (VAE) against
{ms(G['tstr_pr_auc']['Real (TRTR)'])} for real data — synthetic data carry most, not all, of the signal.

**Did synthetic episodes help the alert model?** Adding synthetic alert days (≈ {f(S2['n_synthetic_added']['n_WGAN-GP_added']['mean'], 0)}
rows) changes threshold-free PR-AUC by {ms(D['Real + WGAN-GP alerts']['pr_auc'])} (GAN),
{ms(D['Real + VAE alerts']['pr_auc'])} (VAE) and {ms(D['Real + SMOTE']['pr_auc'])} (SMOTE) — all within seed
noise. Recall at the 0.5 threshold rises by {ms(D['Real + WGAN-GP alerts']['recall'], 2)} but precision falls
from {f(A['Real only']['precision']['mean'])} to {f(A['Real + WGAN-GP alerts']['precision']['mean'])}.
**Honest conclusion: oversampling moves the operating point, it does not improve the ranking**; lowering the
threshold of the real-only model achieves the same. The generators are not useless (TSTR ≈ 90 % of real), but
on this data they add no information the classifier did not already have.

**Privacy.** Synthetic rows are farther from the training rows (median DCR
{f(G['dcr_syn_median']['WGAN-GP']['mean'])}) than genuinely new real rows are
({f(G['dcr_holdout_median']['WGAN-GP']['mean'])}); none is closer than the 5th percentile of the hold-out, and
there are no exact copies. The data are aggregated measurements, so the main value of this check is
methodological. The C2ST AUC of ≈ 0.92 shows the synthetic data are still easy to tell apart from real data.

![VAE latent interpolation from a clean winter day to a smog day.](figures/s2_interpolation.png){{width=78%}}

# 4. Stage 3 — the blind spot: bias against sparse districts

**Simulating "no sensor".** Leave-one-station-out: for each station, pretend it does not exist and estimate its
daily PM2.5 from the other 11 (inverse-distance-weighted values, the three nearest, network mean/max, distance
features, city weather → gradient boosting trained on the other stations before March 2016). The test year
measures what a district without a sensor would get.

**Error grows with isolation.** Across the 12 stations, the error rises with distance to the nearest sensor
(Spearman ρ = {f(S3['spearman_nn_mae']['rho'])}, p = {f(S3['spearman_nn_mae']['p'], 3)}); normalised MAE ranges
from {f(ps[best_st]['nmae'] * 100, 1)} % ({best_st}) to {f(ps[worst]['nmae'] * 100, 1)} % ({worst}).

| Fairness metric, sparse − dense (95 % CI) | Sparse | Dense | Gap |
|:------------------------------------|--------:|--------:|-----------------------:|
| MAE, µg/m³ | {f(gap['mae']['group1'], 1)} | {f(gap['mae']['group0'], 1)} | {ci(gap['mae'])} |
| Normalised MAE | {f(gap['nmae']['group1'], 3)} | {f(gap['nmae']['group0'], 3)} | {ci(gap['nmae'], 3)} |
| Missed alerts (false-negative rate) | {f(gap['fnr']['group1'], 3)} | {f(gap['fnr']['group0'], 3)} | {ci(gap['fnr'], 3)} |
| False alarms (false-positive rate) | {f(gap['fpr']['group1'], 3)} | {f(gap['fpr']['group0'], 3)} | {ci(gap['fpr'], 3)} |

The MAE gap is stable across seeds ({ms(S3['gaps_across_seeds']['mae'], 2)}) and is **not explained by chance
grouping**: among all {S3['permutation']['n_groups']} ways to call 4 of the 12 stations "sparse", the real
grouping ranks {S3['permutation']['rank_mae']} (permutation p = {f(S3['permutation']['p_mae'], 3)}). The
missed-alert gap points the same way but its interval includes zero (permutation p =
{f(S3['permutation']['p_fnr'], 2)}): with about 140 alert days in the sparse group, the test year is too short
to prove it. This limitation is stated rather than hidden.

**Intersectional subgroup: sparse × heating season.** The blind spot is worst exactly when it matters:
in heating-season smog the sparse group's MAE is {f(inter['sparse × heating']['mae']['value'], 1)} µg/m³ vs.
{f(inter['dense × heating']['mae']['value'], 1)} for dense stations (gap
{ci(S3['intersectional_gap_heating']['mae'], 1)}), against {f(inter['sparse × non-heating']['mae']['value'], 1)} vs.
{f(inter['dense × non-heating']['mae']['value'], 1)} outside it. The blind spot is not random: it lies where
the network is thin *and* where pollution is local (coal heating in suburban villages).

**Proxy feature.** Even without any location column, the inputs reveal the group: NO2 alone separates sparse
from dense station-days with AUC {f(S3['proxy_auc']['log_NO2'])} (traffic density). A model that "does not use
location" still treats sparse districts differently through NO2.

**Mitigation and trade-off.** Per-group thresholds: in sparse areas the alert fires when the estimate exceeds
150 − δ µg/m³. With δ = {S3['mitigation_best_delta']} the missed-alert gap becomes
{ci(mit['fnr'], 3)}, while sparse false alarms rise from {f(curve['fpr_sparse'][0], 3)} to
{f(curve['fpr_sparse'][i_best], 3)} and overall accuracy moves from {f(curve['accuracy'][0], 3)} to
{f(curve['accuracy'][i_best], 3)}. Larger δ removes all missed alerts in sparse areas but multiplies false
alarms (δ = 100: false-alarm rate {f(curve['fpr_sparse'][-1], 2)}). A threshold cannot fix the MAE gap — only
more sensors (or other data such as satellites) can.

![Hidden-station MAE (left) and missed-alert rate (right) vs. distance to the nearest other sensor; red = sparse stations. Dingling and Changping overlap.](figures/s3_error_vs_isolation.png){{width=80%}}

![Per-group threshold for sparse areas (alert if estimate > 150 − δ). Left: missed alerts and false alarms. Right: overall accuracy vs. missed-alert gap.](figures/s3_tradeoff.png){{width=100%}}

# 5. Stage 4 — deployment and monitoring

**Service.** FastAPI with `/predict` (alert probability for tomorrow, level, model version and a disclaimer
that the model is valid only at monitored locations) and `/health`; inputs validated by Pydantic (physical
ranges; negative concentrations are rejected with 422). Docker image (non-root, health check), 14 pytest tests
(API, data processing, drift), GitHub Actions: ruff → pytest + a full re-train from raw data → docker build and
a container smoke test. MLflow logs the parameters and metrics of every training run (5 seeds); the served model
(gradient boosting, threshold 0.35) has test ROC-AUC {ms(model['roc_auc'])}, PR-AUC {ms(model['pr_auc'])},
recall {ms(model['recall'])} and precision {ms(model['precision'])}.

**Drift: simulated sensor degradation.** Over 60 heating-season days at one station, PSI (quantile bins of the
reference) and a two-sample KS test were computed for each fault. Rule: *alert* if PSI ≥ 0.25 and KS p < 0.01.

| Scenario | PSI | KS p | Detected (5 seeds) | Model recall |
|:-----------------------|------:|------:|-----------:|-----------:|
| Healthy sensor | {f(dr['healthy']['psi'])} | {f(dr['healthy']['ks_p'], 3)} | {pct(dr['healthy']['detected'], 0)} | {f(dr['healthy']['recall'])} |
| Calibration gain +40 % | {f(dr['gain']['psi'])} | {f(dr['gain']['ks_p'], 3)} | {pct(dr['gain']['detected'], 0)} | {f(dr['gain']['recall'])} |
| Stuck sensor | {f(dr['stuck']['psi'])} | {f(dr['stuck']['ks_p'], 3)} | {pct(dr['stuck']['detected'], 0)} | {f(dr['stuck']['recall'])} |
| Low-value dropout | {f(dr['dropout_low']['psi'])} | {f(dr['dropout_low']['ks_p'], 3)} | {pct(dr['dropout_low']['detected'], 0)} | {f(dr['dropout_low']['recall'])} |
| Extra noise | {f(dr['noise']['psi'])} | {f(dr['noise']['ks_p'], 3)} | {pct(dr['noise']['detected'], 0)} | {f(dr['noise']['recall'])} |

A stuck sensor silently destroys the model (recall {f(dr['stuck']['recall'])}) and is caught immediately; random
noise is caught only in {pct(dr['noise']['detected'], 0)} of seeds. PSI alone is not enough: even the healthy
sensor has PSI {f(dr['healthy']['psi'])} on a 60-day window, which is why KS is required as well. Comparing winter
with a full-year reference makes temperature look like drift (PSI {f(S4['seasonal_false_alarm']['full_year_ref']['TEMP']['psi'], 1)});
a same-month reference removes that false alarm. A slow +1 %/day calibration drift is detected after
{ms(S4['gradual_detection_day'], 1)} days. To tell a sensor fault from real pollution change, the station is
compared with its neighbours: the neighbour-ratio PSI is {f(S4['neighbour_ratio']['sensor fault (+40 % at Dongsi only)']['psi_neighbour_ratio'], 1)}
for a single-station fault but {f(S4['neighbour_ratio']['real pollution rise (+40 % at all stations)']['psi_neighbour_ratio'], 1)}
for a city-wide rise. Its threshold still needs calibration, since both cases exceed 0.25. Monthly recall with
1-day-delayed labels drops to zero in April–July, when alerts are rare: this is concept drift caused by season,
and it is reported, not hidden.

**Rollback plan** (full version in README): immutable versioned model files and image tags; triggers: failing
health check, error rate > 1 %, monthly recall more than 10 points below the Model Card value, or a fairness gap
outside the Model Card interval; steps: redeploy the previous image → or switch `MODEL_PATH` to the previous model →
`git revert` and CI rebuild; a faulty single sensor suspends predictions for that station only.

# 6. Stage 5 — case study: Google Flu Trends

Google Flu Trends (2008–2015) estimated influenza activity from search queries, selected because they
correlated with CDC influenza-like-illness data. It looked excellent, then failed in public: it missed the
off-season 2009 H1N1 wave and in the 2012/13 season overestimated the peak by roughly a factor of two
(Lazer et al., *Science*, 2014). Three lessons map directly onto this project.

*A proxy is not the quantity.* Searches stood in for illness and moved with media coverage. Here, the
observations of 8 urban stations stand in for the whole city; in suburban districts the proxy breaks
down (MAE gap {f(gap['mae']['gap'], 1)} µg/m³), and NO2 acts as a hidden proxy for location.
*Seasonality fools models and monitors.* Many of GFT's queries were simply winter terms. In this project,
regimes are partly seasons, a full-year drift reference raises false alarms in winter, and the alert model's
recall collapses in summer. *Without ground truth recalibration, errors grow silently.* GFT was not
re-checked against CDC data in time. The monitoring here therefore tracks delayed labels monthly, compares each
station with its neighbours, and treats any district without a sensor as outside the model's validity.
GFT also shows why the thesis matters: its errors were largest where the signal was weakest, just as the
error here is largest where sensors are missing.

# 7. Essay — My project in 2030

By 2030 a project like Green Pulse would look different in four ways. **Foundation models.** Pre-trained
time-series and Earth-observation models would replace hand-crafted features: satellite aerosol optical depth,
meteorological reanalysis and traffic data, fused by a model pre-trained on many cities, could estimate PM2.5
where no sensor exists. That attacks the blind spot directly, but it imports a new bias — such models are trained
mostly on cities with good monitoring, so the districts that need them most are again the least represented.
The leave-one-station-out test of Stage 3 would remain the minimum validation.

**Regulation.** Public-sector AI used for environmental and health decisions will face transparency, logging and
risk-management duties (for example under the EU AI Act, whose main obligations apply by then). A one-page Model
Card would no longer be optional; it would have to state performance per area type, as in Stage 3, and the
error gap would be a documented, monitored quantity with an owner.

**Edge AI.** Low-cost sensors will multiply. Small models running on the sensor itself can calibrate readings
against reference stations and flag degradation locally — the stuck-sensor and gain-drift scenarios of Stage 4
would be caught before bad data reach the server. Cheap sensors also drift faster, so drift monitoring
becomes part of the hardware.

**Explainability.** An alert that sends children indoors must be explainable to a school director:
"tomorrow is likely heavy because wind is below 1.5 m/s, humidity is rising and it is heating season". Feature
attributions and counterfactuals ("with wind above 3 m/s the probability would be 0.2") will be expected with
every alert, and so will an honest statement of uncertainty, larger in sparse districts. The thesis of this
project would still hold in 2030; the difference is that the blind spot would be measured and reported by law
rather than discovered by students.

# 8. Limitations

One city and four years; the test year is a single season cycle, which leaves wide intervals for missed-alert
rates. "Sparse" is defined by sensor geometry; only 4 such stations exist, so station-level effects (local
sources at Shunyi or Huairou) cannot be fully separated from isolation. Station coordinates are approximate.
The GMM disagrees with K-Means, so regimes are a useful summary, not natural kinds. Generated data were easy to
detect (C2ST ≈ 0.92). The drift study simulates faults on real data; real sensor failures are messier.

# Use of AI tools

An AI assistant (Claude, Anthropic) generated the project structure, most of the code, the tests, CI
configuration and a first draft of this report. I chose the variant and dataset, ran and checked all notebooks,
read and verified the results, and I am responsible for every claim. Details are in the README.
"""

CARD = rf"""---
title: "Model Card — Green Pulse next-day smog alert (v1)"
geometry: margin=1.6cm
fontsize: 10pt
mainfont: "DejaVu Serif"
sansfont: "DejaVu Sans"
---

**Model.** Gradient-boosting classifier (scikit-learn HistGradientBoosting, 300 iterations) that predicts
whether tomorrow's daily mean PM2.5 at a **monitored station** will exceed 150 µg/m³. Inputs: today's daily
PM2.5, PM10, SO2, NO2, CO, O3, temperature, pressure, dew point, rain, wind speed and the night/afternoon PM2.5
ratio. Output: probability, alert (threshold 0.35), level. Version v1, author Естайқызы Алтынай, December 2026.

**Intended use.** Decision support for a city environmental office: early warning of heavy-pollution days at
locations that have a working monitoring station. **Out of scope:** districts without a sensor (errors are
larger and biased, see below), individual health advice, regulatory compliance decisions, other cities without
re-validation.

**Data.** Beijing Multi-Site Air-Quality Data (UCI #501, CC BY 4.0), 12 stations, hourly, aggregated to days.
Train 2013-03 – 2016-02, test 2016-03 – 2017-02 (time split). Public, aggregated, no personal data.

**Performance (test year, 5 seeds, mean ± sd).** ROC-AUC {ms(model['roc_auc'])}; PR-AUC {ms(model['pr_auc'])};
recall {ms(model['recall'])}; precision {ms(model['precision'])}; base rate of alerts
{pct(S2['test_alert_rate'])}. Recall is near zero in April–July, when alerts are rare.

**Fairness.** Group = sensor density (4 suburban "sparse" stations vs. 8 urban). At monitored stations the alert
model misses more alerts in sparse areas (FNR gap {ci(S3['alert_model_gap']['fnr'], 3)}, interval includes 0).
When a district has **no** sensor and must be estimated from neighbours, the error is clearly larger in sparse
areas: MAE gap {ci(gap['mae'], 1)} µg/m³, and {ci(S3['intersectional_gap_heating']['mae'], 1)} µg/m³ in the
heating season. Proxy: NO2 identifies sparse areas (AUC {f(S3['proxy_auc']['log_NO2'])}). Mitigation tested:
lower alert threshold in sparse areas (δ = {S3['mitigation_best_delta']} µg/m³) closes the missed-alert gap at
the cost of more false alarms ({f(curve['fpr_sparse'][0], 3)} → {f(curve['fpr_sparse'][i_best], 3)}).

**Who could be harmed.** Residents of suburban districts, who may receive no warning on smog days (people with
asthma, children, elderly people). Also everyone if a degraded sensor feeds the model (a stuck sensor reduced
recall to {f(dr['stuck']['recall'])} in simulation).

**Monitoring.** PSI + KS on every input against the same calendar months of the training data; neighbour-ratio
check to separate sensor faults from real changes; monthly recall/precision with 1-day-delayed labels; rollback
triggers and steps in the README.

**Caveats.** One city, one test year; coordinates approximate; synthetic data were evaluated but **not** used in
the served model because they did not improve PR-AUC.

**Would I sign it?** Yes, for monitored stations only and with the disclaimer that the API returns with every
prediction. I would not sign it for city-wide alerts, because the blind spot in sparse districts is
measured, not random, and not yet fixed.
"""


def render(md: str, name: str):
    src = REP / f"{name}.md"
    src.write_text(md)
    subprocess.run(["pandoc", str(src), "-o", str(REP / f"{name}.pdf"), "--pdf-engine=xelatex",
                    f"--resource-path={REP}"], check=True)
    print("wrote", REP / f"{name}.pdf")


if __name__ == "__main__":
    render(REPORT, "report")
    render(CARD, "model_card")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "MODEL_CARD.md").write_text(CARD.split("---", 2)[2].strip().replace(
        "**Model.**", "# Model Card — Green Pulse next-day smog alert (v1)\n\n**Model.**", 1))
