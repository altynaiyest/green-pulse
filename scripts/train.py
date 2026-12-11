"""Train the next-day alert model, log runs to MLflow, save the deployable bundle.

    python scripts/train.py                 # 5 seeds logged, seed 0 saved as models/alert_model.joblib
    python scripts/train.py --version v2    # also writes models/alert_model_v2.joblib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from greenpulse.data import build_all, model_frame, temporal_split  # noqa: E402
from greenpulse.generative import X_COLS, alert_clf, eval_alert, label_from_gen, to_gen_space  # noqa: E402
from greenpulse.utils import SEEDS, mean_sd, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--threshold", type=float, default=0.35,
                    help="probability threshold; 0.35 favours catching alerts over avoiding false alarms")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    sd, _ = build_all()
    tr, te = temporal_split(model_frame(sd))
    Gtr, Gte = to_gen_space(tr), to_gen_space(te)
    Xtr, ytr = Gtr[X_COLS].values, label_from_gen(Gtr)
    Xte, yte = Gte[X_COLS].values, label_from_gen(Gte)

    mlflow = None
    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("green-pulse-alert")

    runs, models = [], {}
    for s in SEEDS:
        clf = alert_clf(s).fit(Xtr, ytr)
        m05 = eval_alert(clf, Xte, yte, 0.5)
        mt = eval_alert(clf, Xte, yte, args.threshold)
        runs.append(mt)
        models[s] = clf
        if mlflow:
            with mlflow.start_run(run_name=f"{args.version}-seed{s}"):
                mlflow.log_params({"seed": s, "model": "HistGradientBoosting", "max_iter": 300, "lr": 0.05,
                                   "threshold": args.threshold, "features": ",".join(X_COLS),
                                   "train_period": "2013-03..2016-02", "test_period": "2016-03..2017-02",
                                   "version": args.version})
                mlflow.log_metrics({f"test_{k}": v for k, v in mt.items()})
                mlflow.log_metrics({f"test_{k}_at0.5": v for k, v in m05.items()})
    summary = {k: mean_sd([r[k] for r in runs]) for k in runs[0]}
    print({k: f"{v['mean']:.3f} ± {v['sd']:.3f}" for k, v in summary.items()})

    bundle = {"model": models[0], "features": X_COLS, "threshold": args.threshold, "version": args.version,
              "trained_on": "Beijing Multi-Site Air-Quality, 2013-03-01..2016-02-29, 12 stations",
              "test_metrics": runs[0]}
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(bundle, out / f"alert_model_{args.version}.joblib")
    joblib.dump(bundle, out / "alert_model.joblib")
    # reference sample for drift monitoring (training-period raw inputs)
    tr[["date", "station", "month", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN",
        "WSPM", "night_noon_ratio"]].to_csv(out / "reference_inputs.csv.gz", index=False)
    save_json({"version": args.version, "threshold": args.threshold, "test_summary_5_seeds": summary},
              f"model_{args.version}.json")


if __name__ == "__main__":
    main()
