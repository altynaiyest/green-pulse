---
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
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{caption}
  - \captionsetup{font=small}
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
kept if at least 18 hourly PM2.5 values exist, giving 17,416 station-days and
1,461 city-days. The alert event is tomorrow's daily PM2.5 above 150 µg/m³ (China AQI "heavily
polluted"); 12.6 % of station-days exceed it. All supervised results train on
2013-03 – 2016-02 and test on the unseen year 2016-03 – 2017-02.

# 2. Stage 1 — pollution regimes without labels

**Features and methods.** Each city-day is described by 13 standardised features: log pollutant levels,
the PM2.5/PM10 ratio (dust vs. combustion), the night/afternoon PM2.5 ratio (night-time accumulation under an
inversion) and weather. Clustering: K-Means and a full-covariance Gaussian Mixture (GMM). Dimensionality
reduction: PCA and UMAP, with t-SNE for comparison.

**Number of clusters.** Three of four criteria choose **k = 3**: silhouette (max
0.273), Davies–Bouldin (min
1.331) and Calinski–Harabasz (max
572). GMM-BIC prefers k = 7:
with full covariances BIC rewards describing the density shape, not separating groups.

**Stability (20 bootstrap resamples, ARI against the full-data solution).** K-Means at k = 3 is very stable
(ARI 0.961 ± 0.017, minimum 0.928); the GMM
is not (ARI 0.619 ± 0.196) and agrees only weakly with K-Means (ARI
0.18 ± 0.00). This is a stated weakness: the regimes are dense regions on a continuum,
and the GMM cuts that continuum differently. The labels used later come from K-Means.

**Profiles in plain language.**

| Regime | Days | PM2.5 | CO | O3 | Temp °C | Wind m/s | Heating season | Days > 150 |
|:-----------------------|----:|-----:|-----:|----:|-----:|-----:|------:|------:|
| Clean, dry, windy | 341 | 26 | 602 | 51 | 6.5 | 2.5 | 55 % | 0.0 % |
| Warm humid (ozone season) | 655 | 66 | 906 | 83 | 23.3 | 1.6 | 0 % | 2.8 % |
| Winter stagnant smog | 465 | 138 | 2160 | 25 | 4.9 | 1.4 | 64 % | 34.2 % |

*Clean days* come with strong dry wind; *warm humid days* are summer, low wind, high ozone; *winter smog*
combines calm air, heating-season coal (CO, SO2 three to four times higher) and one third of its days above
the alert level. PCA keeps 66 % of the variance in two components and shows one
continuous cloud (PC1 = pollution load, PC2 = season). UMAP and t-SNE separate the regimes more visibly, but
their between-group distances are not interpretable — they preserve neighbourhoods, not distances.

**The trap: null models.** The same pipeline was run on two data sets that contain no clusters by
construction: every column permuted independently, and a single Gaussian with the real mean and covariance.
On the single Gaussian K-Means still finds a "clean" split: silhouette
0.213 ± 0.004 at k = 2 and bootstrap ARI 0.88 ± 0.06 — stable, good-looking and
meaningless. Neither silhouette nor stability alone proves that clusters exist. The evidence accepted here is
the *gap to the null*: at k = 3 the real silhouette (0.273) is above the Gaussian
(0.188 ± 0.002) and permuted (0.072 ± 0.002) nulls, and the regimes have a physical
meaning the null data cannot reproduce.

![The null-model trap. Left: a single Gaussian with no clusters is still split "convincingly" by K-Means. Middle and right: silhouette and bootstrap ARI on real vs. null data.](figures/s1_null_model.png){width=100%}

# 3. Stage 2 — VAE vs. WGAN-GP for rare smog episodes

**Set-up.** A record is one station-day: today's pollutants (log), weather, night/afternoon ratio and
*tomorrow's* PM2.5 (13 dimensions, standardised). A 20 % random part of the training period is held out only
for the privacy check. Models: a VAE (MLP encoder/decoder, 8-d latent) and a WGAN-GP (MLP generator and critic,
gradient penalty 10). Both are trained on the same rows, five seeds each.

**β-sweep.** Increasing β trades reconstruction for a Gaussian latent: from β = 0.1 to β = 4 the
reconstruction error grows from 0.39 to 5.67,
active latent units fall from 8 to 2
(posterior collapse) and k-NN recall of real data falls from 0.69 to
0.003, and the share of generated alert days falls from
11.2 % to 0.5 %: large-β samples are "average days"
and lose exactly the rare smog tail this stage is about. β = 0.1 gave the most
realistic samples and was used. Interpolating in the latent space from a clean winter day to a smog day changes
the sample smoothly and physically: PM2.5 rises from 10 to 270
µg/m³ while wind falls from 3.5 to 1.0 m/s and dew point rises
from -20 to -4 °C.

| Metric (mean ± sd, 5 seeds) | VAE | WGAN-GP | Real data |
|:----------------------------|----------------:|----------------:|----------------:|
| C2ST AUC (0.5 = indistinguishable) — main quality metric | 0.920 ± 0.010 | 0.926 ± 0.023 | — |
| Mean marginal Wasserstein (std. units) | 0.104 ± 0.005 | 0.077 ± 0.005 | — |
| k-NN precision / recall | 0.76 / 0.68 | 0.61 / 0.75 | — |
| Share of alert days generated | 0.115 ± 0.013 | 0.126 ± 0.019 | 0.127 |
| TSTR PR-AUC on the real test year | 0.475 ± 0.045 | 0.522 ± 0.027 | 0.578 ± 0.014 (TRTR) |
| Median distance to closest training record | 1.044 ± 0.014 | 1.163 ± 0.012 | 0.721 ± 0.004 (hold-out) |

**Mode collapse.** Tested three ways: k-NN recall (share of real points inside the synthetic manifold:
0.75 for the GAN), coverage of the three Stage-1 regimes (Jensen–Shannon
divergence ≈ 0 for both models), and the share of rare alert days (12.6 %
generated vs. 12.7 % real; severe > 250 µg/m³ days
3.4 %). A collapsed GAN would lose the rare tail first; it did not.

**Train on synthetic, test on real.** A classifier trained only on synthetic rows reaches PR-AUC
0.522 ± 0.027 (GAN) and 0.475 ± 0.045 (VAE) against
0.578 ± 0.014 for real data — synthetic data carry most, not all, of the signal.

**Did synthetic episodes help the alert model?** Adding synthetic alert days (≈ 2496
rows) changes threshold-free PR-AUC by 0.002 ± 0.017 (GAN),
-0.014 ± 0.018 (VAE) and -0.003 ± 0.027 (SMOTE) — all within seed
noise. Recall at the 0.5 threshold rises by 0.24 ± 0.03 but precision falls
from 0.61 to 0.50.
**Honest conclusion: oversampling moves the operating point, it does not improve the ranking**; lowering the
threshold of the real-only model achieves the same. The generators are not useless (TSTR ≈ 90 % of real), but
on this data they add no information the classifier did not already have.

**Privacy.** Synthetic rows are farther from the training rows (median DCR
1.16) than genuinely new real rows are
(0.72); none is closer than the 5th percentile of the hold-out, and
there are no exact copies. The data are aggregated measurements, so the main value of this check is
methodological. The C2ST AUC of ≈ 0.92 shows the synthetic data are still easy to tell apart from real data.

![VAE latent interpolation from a clean winter day to a smog day.](figures/s2_interpolation.png){width=78%}

# 4. Stage 3 — the blind spot: bias against sparse districts

**Simulating "no sensor".** Leave-one-station-out: for each station, pretend it does not exist and estimate its
daily PM2.5 from the other 11 (inverse-distance-weighted values, the three nearest, network mean/max, distance
features, city weather → gradient boosting trained on the other stations before March 2016). The test year
measures what a district without a sensor would get.

**Error grows with isolation.** Across the 12 stations, the error rises with distance to the nearest sensor
(Spearman ρ = 0.71, p = 0.009); normalised MAE ranges
from 6.9 % (Nongzhanguan) to 17.2 % (Dingling).

| Fairness metric, sparse − dense (95 % CI) | Sparse | Dense | Gap |
|:------------------------------------|--------:|--------:|-----------------------:|
| MAE, µg/m³ | 10.6 | 7.1 | +3.46 [+2.81, +4.21] |
| Normalised MAE | 0.155 | 0.086 | +0.069 [+0.059, +0.080] |
| Missed alerts (false-negative rate) | 0.112 | 0.067 | +0.045 [-0.012, +0.117] |
| False alarms (false-positive rate) | 0.021 | 0.008 | +0.013 [+0.004, +0.023] |

The MAE gap is stable across seeds (3.34 ± 0.07) and is **not explained by chance
grouping**: among all 495 ways to call 4 of the 12 stations "sparse", the real
grouping ranks 5 (permutation p = 0.010). The
missed-alert gap points the same way but its interval includes zero (permutation p =
0.19): with about 140 alert days in the sparse group, the test year is too short
to prove it. This limitation is stated rather than hidden.

**Intersectional subgroup: sparse × heating season.** The blind spot is worst exactly when it matters:
in heating-season smog the sparse group's MAE is 14.9 µg/m³ vs.
9.7 for dense stations (gap
+5.2 [+3.8, +6.9]), against 8.4 vs.
5.9 outside it. The blind spot is not random: it lies where
the network is thin *and* where pollution is local (coal heating in suburban villages).

**Proxy feature.** Even without any location column, the inputs reveal the group: NO2 alone separates sparse
from dense station-days with AUC 0.73 (traffic density). A model that "does not use
location" still treats sparse districts differently through NO2.

**Mitigation and trade-off.** Per-group thresholds: in sparse areas the alert fires when the estimate exceeds
150 − δ µg/m³. With δ = 10 the missed-alert gap becomes
-0.018 [-0.063, +0.029], while sparse false alarms rise from 0.021 to
0.031 and overall accuracy moves from 0.979 to
0.978. Larger δ removes all missed alerts in sparse areas but multiplies false
alarms (δ = 100: false-alarm rate 0.47). A threshold cannot fix the MAE gap — only
more sensors (or other data such as satellites) can.

![Hidden-station MAE (left) and missed-alert rate (right) vs. distance to the nearest other sensor; red = sparse stations. Dingling and Changping overlap.](figures/s3_error_vs_isolation.png){width=80%}

![Per-group threshold for sparse areas (alert if estimate > 150 − δ). Left: missed alerts and false alarms. Right: overall accuracy vs. missed-alert gap.](figures/s3_tradeoff.png){width=100%}

# 5. Stage 4 — deployment and monitoring

**Service.** FastAPI with `/predict` (alert probability for tomorrow, level, model version and a disclaimer
that the model is valid only at monitored locations) and `/health`; inputs validated by Pydantic (physical
ranges; negative concentrations are rejected with 422). Docker image (non-root, health check), 14 pytest tests
(API, data processing, drift), GitHub Actions: ruff → pytest + a full re-train from raw data → docker build and
a container smoke test. MLflow logs the parameters and metrics of every training run (5 seeds); the served model
(gradient boosting, threshold 0.35) has test ROC-AUC 0.904 ± 0.001, PR-AUC 0.576 ± 0.012,
recall 0.585 ± 0.019 and precision 0.573 ± 0.014.

**Drift: simulated sensor degradation.** Over 60 heating-season days at one station, PSI (quantile bins of the
reference) and a two-sample KS test were computed for each fault. Rule: *alert* if PSI ≥ 0.25 and KS p < 0.01.

| Scenario | PSI | KS p | Detected (5 seeds) | Model recall |
|:-----------------------|------:|------:|-----------:|-----------:|
| Healthy sensor | 0.33 | 0.022 | 0 % | 0.65 |
| Calibration gain +40 % | 1.15 | 0.000 | 100 % | 0.80 |
| Stuck sensor | 8.29 | 0.000 | 100 % | 0.05 |
| Low-value dropout | 2.12 | 0.007 | 100 % | 0.65 |
| Extra noise | 0.46 | 0.043 | 40 % | 0.64 |

A stuck sensor silently destroys the model (recall 0.05) and is caught immediately; random
noise is caught only in 40 % of seeds. PSI alone is not enough: even the healthy
sensor has PSI 0.33 on a 60-day window, which is why KS is required as well. Comparing winter
with a full-year reference makes temperature look like drift (PSI 5.9);
a same-month reference removes that false alarm. A slow +1 %/day calibration drift is detected after
45.6 ± 7.4 days. To tell a sensor fault from real pollution change, the station is
compared with its neighbours: the neighbour-ratio PSI is 7.7
for a single-station fault but 1.0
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
down (MAE gap 3.5 µg/m³), and NO2 acts as a hidden proxy for location.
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
