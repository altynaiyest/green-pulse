# %% [markdown]
# # Green Pulse — Stage 4: deployment and drift monitoring
#
# The deployed service (`src/greenpulse/api/main.py`) answers: *given today's readings at a monitoring
# station, will tomorrow's daily PM2.5 exceed 150 µg/m³?* This notebook
# 1. reloads the model bundle produced by `scripts/train.py` (5 seeds logged in MLflow);
# 2. calls the API in-process;
# 3. **simulates sensor degradation** and checks that PSI + KS detect it;
# 4. shows why the reference window must be season-matched, and how to tell a broken sensor from a
#    real change in air quality.

# %%
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from fastapi.testclient import TestClient

from greenpulse.data import build_all, model_frame, temporal_split
from greenpulse.model import AlertModel, dataset_to_raw
from greenpulse.drift import psi, check_drift, degrade, PSI_ALERT, KS_ALPHA
from greenpulse.generative import to_gen_space, label_from_gen, X_COLS
from greenpulse.api.main import app
from greenpulse.utils import savefig, save_json, mean_sd, load_json, SEEDS

sns.set_theme(style="whitegrid")
model = AlertModel("../models/alert_model.joblib")
print("model", model.version, "threshold", model.threshold)
print(json.dumps(load_json(f"model_{model.version}.json")["test_summary_5_seeds"], indent=1))

# %% [markdown]
# ## 1. MLflow runs

# %%
import mlflow
mlflow.set_tracking_uri(f"sqlite:///{pathlib.Path.cwd().parent / 'mlflow.db'}")
runs = mlflow.search_runs(experiment_names=["green-pulse-alert"])
display(runs[["tags.mlflow.runName", "params.seed", "params.threshold", "metrics.test_pr_auc", "metrics.test_recall",
              "metrics.test_precision", "metrics.test_f1"]].sort_values("tags.mlflow.runName"))

# %% [markdown]
# ## 2. The API in action

# %%
client = TestClient(app)
print(client.get("/health").json())
example = {"pm25": 180.0, "pm10": 210.0, "so2": 35.0, "no2": 90.0, "co": 2500.0, "o3": 15.0, "temp": -2.0,
           "pres": 1025.0, "dewp": -8.0, "rain": 0.0, "wspm": 1.1, "night_noon_ratio": 1.3}
print(json.dumps(client.post("/predict", json=example).json(), indent=1))
print(client.post("/predict", json={**example, "pm25": -1}).status_code, "<- invalid input is rejected (422)")

# %% [markdown]
# ## 3. Drift simulation: a degrading PM2.5 sensor at Dongsi
# Reference = training-period readings **of the same calendar months** (season-matched).
# Current window = 60 days of the test year (Nov–Dec 2016: heating season, the hardest case).

# %%
sd, _ = build_all()
md = model_frame(sd)
tr, te = temporal_split(md)
ref_all = pd.read_csv("../models/reference_inputs.csv.gz", parse_dates=["date"])
STATION = "Dongsi"
win = te[(te.station == STATION) & (te.date >= "2016-11-01") & (te.date < "2016-12-31")].copy()
ref = ref_all[ref_all.month.isin(win.date.dt.month.unique())]
print(len(win), "days in window;", len(ref), "reference station-days")

FEATS = ["PM2.5", "PM10", "CO", "NO2", "TEMP", "WSPM"]
y_win = label_from_gen(to_gen_space(win))
rows = []
for kind in ["healthy", "gain", "noise", "stuck", "dropout_low"]:
    for s in SEEDS:
        rng = np.random.default_rng(s)
        cur = win.copy()
        if kind != "healthy":
            cur["PM2.5"] = degrade(cur["PM2.5"], kind, rng).values
        rep = check_drift(ref, cur, ["PM2.5"])
        prob = model.predict_proba(dataset_to_raw(cur))
        rows.append({"scenario": kind, "seed": s, "psi": rep.loc["PM2.5", "psi"], "ks_p": rep.loc["PM2.5", "ks_p"],
                     "status": rep.loc["PM2.5", "status"], "alert_rate": (prob >= model.threshold).mean(),
                     "recall": ((prob >= model.threshold) & (y_win == 1)).sum() / max((y_win == 1).sum(), 1)})
drift = pd.DataFrame(rows)
summary = drift.groupby("scenario").agg(psi=("psi", "mean"), psi_sd=("psi", "std"), ks_p=("ks_p", "median"),
                                        detected=("status", lambda x: (x == "alert").mean()),
                                        alert_rate=("alert_rate", "mean"), recall=("recall", "mean"))
display(summary.round(4))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for kind, c in [("healthy", "k"), ("gain", "C1"), ("stuck", "C3"), ("dropout_low", "C2")]:
    rng = np.random.default_rng(0)
    y = win["PM2.5"].values if kind == "healthy" else degrade(win["PM2.5"], kind, rng).values
    axes[0].plot(win.date, y, label=kind, c=c, lw=1.2)
axes[0].set(title=f"{STATION}: PM2.5 as reported by a degrading sensor", ylabel="µg/m³"); axes[0].legend()
axes[1].bar(summary.index, summary.psi, yerr=summary.psi_sd, color="grey")
axes[1].axhline(PSI_ALERT, c="r", ls="--", label=f"PSI alert {PSI_ALERT}"); axes[1].legend()
axes[1].set(title="PSI of PM2.5 vs season-matched reference (5 seeds)")
plt.tight_layout(); savefig(fig, "s4_drift_scenarios.png"); plt.show()

# %% [markdown]
# **Weak spot found:** the *noise* scenario (multiplicative noise, same median) is only partly
# detected by PSI on the marginal distribution, because heating-season PM2.5 is already extremely
# variable. Clipping at 150 is detected because it removes the whole upper tail.
#
# ## 4. Why the reference must be season-matched (false alarm demo)

# %%
healthy_jan = te[(te.station == STATION) & (te.date.dt.month == 1)]
naive = check_drift(ref_all, healthy_jan, FEATS)
matched = check_drift(ref_all[ref_all.month == 1], healthy_jan, FEATS)
cmp_ = pd.concat({"full-year reference": naive[["psi", "status"]], "January reference": matched[["psi", "status"]]}, axis=1)
display(cmp_.round(3))

# %% [markdown]
# Against a full-year reference, a *perfectly healthy* January sensor triggers drift alerts on
# temperature (and pollutants) — that is seasonality, not drift. With a same-month reference the
# alarms disappear. Our monitor therefore always compares with the same calendar months.
#
# ## 5. Gradual calibration drift: how many days until detection?
# Bias grows by +1 % per day from 1 November 2016. Every day we compare the last 30 days with the
# season-matched reference. Repeated for 5 stations (seeds = station choice).

# %%
delays = []
stations5 = ["Dongsi", "Tiantan", "Guanyuan", "Wanliu", "Aotizhongxin"]
fig, ax = plt.subplots(figsize=(9, 3.5))
for st in stations5:
    series = te[(te.station == st) & (te.date >= "2016-11-01") & (te.date < "2017-02-01")].set_index("date")["PM2.5"]
    drifted = degrade(series, "gradual", np.random.default_rng(0))
    trace = []
    for i in range(30, len(series)):
        cur = drifted.iloc[i - 30:i]
        refm = ref_all[ref_all.month.isin(cur.index.month.unique())]["PM2.5"]
        rep = check_drift(pd.DataFrame({"x": refm}), pd.DataFrame({"x": cur.values}), ["x"]).loc["x"]
        trace.append((series.index[i], rep.psi, rep.status))
    tr_df = pd.DataFrame(trace, columns=["date", "psi", "status"])
    hit = tr_df[tr_df.status == "alert"]
    day = (hit.date.iloc[0] - pd.Timestamp("2016-11-01")).days if len(hit) else np.nan
    delays.append({"station": st, "detection_day": day, "bias_at_detection_pct": day})  # +1 %/day => bias % = day
    ax.plot(tr_df.date, tr_df.psi, label=st)
ax.axhline(PSI_ALERT, c="r", ls="--"); ax.set(title="Rolling 30-day PSI under +1 %/day calibration drift", ylabel="PSI"); ax.legend(fontsize=8)
savefig(fig, "s4_gradual_drift.png"); plt.show()
delays = pd.DataFrame(delays); display(delays)
print("detection day:", mean_sd(delays.detection_day.dropna()))

# %% [markdown]
# ## 6. Broken sensor or real pollution change? The neighbour-ratio check
# Real changes in air quality move **all** nearby stations together; a failing sensor moves alone.
# Monitoring the ratio *station / median of the other stations* separates the two.

# %%
wide = sd.pivot(index="date", columns="station", values="PM2.5")
ratio_ref = (wide[STATION] / wide.drop(columns=STATION).median(axis=1))[wide.index < "2016-03-01"].dropna()
win_wide = wide[(wide.index >= "2016-11-01") & (wide.index < "2016-12-31")]
cases = {}
others_med = win_wide.drop(columns=STATION).median(axis=1)
cases["sensor fault (+40 % at Dongsi only)"] = (win_wide[STATION] * 1.4) / others_med
cases["real pollution rise (+40 % at all stations)"] = (win_wide[STATION] * 1.4) / (others_med * 1.4)
ratio_rows = {}
for k, r in cases.items():
    rep = check_drift(pd.DataFrame({"r": ratio_ref}), pd.DataFrame({"r": r.dropna()}), ["r"]).loc["r"]
    raw_rep = check_drift(ref_all[ref_all.month.isin([11, 12])], pd.DataFrame({"PM2.5": win_wide[STATION] * 1.4}), ["PM2.5"]).loc["PM2.5"]
    ratio_rows[k] = {"psi_raw_PM2.5": raw_rep.psi, "status_raw": raw_rep.status, "psi_neighbour_ratio": rep.psi, "status_ratio": rep.status}
ratio_tbl = pd.DataFrame(ratio_rows).T
display(ratio_tbl)

# %% [markdown]
# Both cases look identical on the raw PM2.5 distribution; only the neighbour ratio tells them apart.
# → **First action when the PSI alert fires:** check the neighbour ratio. If only one station moved,
# it is a sensor (data-quality) problem: flag the station, stop serving its predictions, send a technician.
# If all stations moved, it is a real change in the inputs (covariate drift): the model may still be valid,
# so check performance on the newest labelled days before retraining.
#
# ## 7. Concept drift: performance monitoring with 1-day-delayed labels
# Labels arrive one day later (tomorrow's PM2.5 is measured), so we can track rolling recall and
# precision. A drop with *stable* inputs = concept drift (the input→output relation changed).

# %%
Gte = to_gen_space(te)
prob = model.clf.predict_proba(Gte[X_COLS].values)[:, 1]
mon = pd.DataFrame({"date": te.date.values, "y": label_from_gen(Gte), "pred": (prob >= model.threshold).astype(int)})
mon["tp"] = (mon.y == 1) & (mon.pred == 1); mon["pos"] = mon.y == 1; mon["pp"] = mon.pred == 1
g = mon.groupby(pd.Grouper(key="date", freq="MS"))[["tp", "pos", "pp"]].sum()
g["recall"] = g.tp / g.pos.replace(0, np.nan); g["precision"] = g.tp / g.pp.replace(0, np.nan)
display(g.round(3))
fig, ax = plt.subplots(figsize=(9, 3.2))
g[["recall", "precision"]].plot(ax=ax, marker="o"); ax.set_title("Monthly recall / precision in the test year")
savefig(fig, "s4_performance_monitoring.png"); plt.show()

# %%
save_json({"drift_scenarios": summary.round(4).to_dict(orient="index"),
           "seasonal_false_alarm": {"full_year_ref": naive.round(4).to_dict(orient="index"),
                                    "month_ref": matched.round(4).to_dict(orient="index")},
           "gradual_detection_day": mean_sd(delays.detection_day.dropna()),
           "gradual_detail": delays.to_dict(orient="records"),
           "neighbour_ratio": ratio_tbl.to_dict(orient="index"),
           "monthly_performance": g[["recall", "precision", "pos"]].reset_index().astype({"date": str}).round(3).to_dict(orient="records")},
          "stage4.json")
print("saved")
