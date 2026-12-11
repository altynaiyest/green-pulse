"""The deployed model: next-day PM2.5 alert (> 150 ug/m3) for a monitored station."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import ALERT_THRESHOLD

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "alert_model.joblib"

# raw input fields accepted by the API (physical units of the dataset)
RAW_FIELDS = ["pm25", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp", "rain", "wspm", "night_noon_ratio"]


def raw_to_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw daily means -> model features (same transform as generative.to_gen_space, minus target)."""
    f = pd.DataFrame(index=df.index)
    for raw, name in [("pm25", "PM2.5"), ("pm10", "PM10"), ("so2", "SO2"), ("no2", "NO2"), ("co", "CO"), ("o3", "O3")]:
        f[f"log_{name}"] = np.log1p(df[raw].astype(float))
    f["TEMP"], f["PRES"], f["DEWP"] = df["temp"], df["pres"], df["dewp"]
    f["log_RAIN"] = np.log1p(df["rain"].astype(float))
    f["WSPM"] = df["wspm"]
    f["log_night_noon"] = np.log(df["night_noon_ratio"].astype(float).clip(lower=0.05))
    return f


def dataset_to_raw(d: pd.DataFrame) -> pd.DataFrame:
    """Station-daily table (dataset column names) -> API raw field names."""
    m = {"PM2.5": "pm25", "PM10": "pm10", "SO2": "so2", "NO2": "no2", "CO": "co", "O3": "o3", "TEMP": "temp",
         "PRES": "pres", "DEWP": "dewp", "RAIN": "rain", "WSPM": "wspm", "night_noon_ratio": "night_noon_ratio"}
    return d[list(m)].rename(columns=m)


def level(p: float, threshold: float) -> str:
    if p >= threshold:
        return "high"
    if p >= threshold / 2:
        return "elevated"
    return "low"


class AlertModel:
    def __init__(self, path: str | Path | None = None):
        path = Path(path or os.environ.get("MODEL_PATH", DEFAULT_MODEL))
        bundle = joblib.load(path)
        self.clf = bundle["model"]
        self.features = bundle["features"]
        self.threshold = bundle["threshold"]
        self.version = bundle["version"]
        self.trained_on = bundle.get("trained_on", "")
        self.path = str(path)

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        X = raw_to_features(raw)[self.features].values
        return self.clf.predict_proba(X)[:, 1]

    def predict_one(self, record: dict) -> dict:
        p = float(self.predict_proba(pd.DataFrame([record]))[0])
        return {"alert_probability": round(p, 4), "alert": p >= self.threshold, "level": level(p, self.threshold),
                "threshold": self.threshold,
                "alert_definition": f"tomorrow's daily mean PM2.5 > {ALERT_THRESHOLD:.0f} µg/m³"}
