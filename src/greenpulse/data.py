"""Loading, cleaning and daily aggregation of the Beijing Multi-Site Air-Quality data (UCI #501)."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_ZIP = ROOT / "data" / "raw" / "PRSA2017_Data_20130301-20170228.zip"
PROCESSED = ROOT / "data" / "processed"

ALERT_THRESHOLD = 150.0   # China AQI: daily PM2.5 > 150 ug/m3 = "heavily polluted"
MIN_HOURS = 18            # a station-day needs at least 18 valid hourly PM2.5 values
MAX_GAP = 6               # gaps of up to 6 hours are linearly interpolated
SPARSE_RADIUS_KM = 15.0
SPARSE_MAX_NEIGHBOURS = 2  # "sparse" = fewer than 3 other sensors within 15 km
TRAIN_END = "2016-03-01"   # train 2013-03..2016-02, test 2016-03..2017-02

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
NUMERIC = POLLUTANTS + WEATHER

# Approximate coordinates of the 12 national monitoring stations (public station lists)
STATION_COORDS = {
    "Aotizhongxin": (39.982, 116.397),
    "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220),
    "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339),
    "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628),
    "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655),
    "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287),
    "Wanshouxigong": (39.878, 116.352),
}


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (*a, *b))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(h)))


def station_density_table() -> pd.DataFrame:
    """Per station: distance to the nearest other sensor, number of sensors within 15 km, sparse flag."""
    rows = []
    for s, c in STATION_COORDS.items():
        d = np.array([haversine_km(c, c2) for s2, c2 in STATION_COORDS.items() if s2 != s])
        n = int((d <= SPARSE_RADIUS_KM).sum())
        rows.append({"station": s, "nn_km": float(d.min()), "n_within_15km": n,
                     "sparse": int(n <= SPARSE_MAX_NEIGHBOURS)})
    return pd.DataFrame(rows).set_index("station")


def load_hourly(path: Path = RAW_ZIP) -> pd.DataFrame:
    """All 12 station files from the UCI zip, with a `datetime` column, sorted by station and time."""
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".csv") and "PRSA_Data_" in n)
        df = pd.concat([pd.read_csv(z.open(n)) for n in names], ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    cols = ["datetime", "station", "hour"] + NUMERIC
    return df[cols].sort_values(["station", "datetime"]).reset_index(drop=True)


def _heating(dates: pd.Series) -> pd.Series:
    md = dates.dt.month * 100 + dates.dt.day      # Beijing central heating: 15 Nov - 15 Mar
    return ((md >= 1115) | (md <= 315)).astype(int)


def daily_station(h: pd.DataFrame) -> pd.DataFrame:
    """Hourly -> one row per station-day (daily means; days with < MIN_HOURS PM2.5 values dropped).

    `night_noon_ratio` = mean PM2.5 at 00-05 h / mean PM2.5 at 12-17 h. A value above 1 means
    pollution builds up at night under a shallow boundary layer (an inversion signature)."""
    h = h.sort_values(["station", "datetime"]).copy()
    h[NUMERIC] = h.groupby("station")[NUMERIC].transform(
        lambda s: s.interpolate(limit=MAX_GAP, limit_direction="both"))
    h["date"] = h["datetime"].dt.normalize()
    g = h.groupby(["station", "date"])
    d = g[NUMERIC].mean()
    d["RAIN"] = g["RAIN"].sum()                    # daily precipitation total, mm
    d["n_pm"] = g["PM2.5"].count()
    night = h[h["hour"] < 6].groupby(["station", "date"])["PM2.5"].mean()
    noon = h[(h["hour"] >= 12) & (h["hour"] < 18)].groupby(["station", "date"])["PM2.5"].mean()
    d["night_noon_ratio"] = (night / noon.clip(lower=1.0)).clip(upper=10.0).reindex(d.index)
    d = d[d["n_pm"] >= MIN_HOURS].drop(columns="n_pm").reset_index()
    d["month"] = d["date"].dt.month
    d["heating"] = _heating(d["date"])
    return d.sort_values(["station", "date"]).reset_index(drop=True)


def add_next_day_target(d: pd.DataFrame) -> pd.DataFrame:
    """pm25_next = tomorrow's daily PM2.5 at the same station (NaN if tomorrow is missing);
    alert_next = 1 if pm25_next > ALERT_THRESHOLD."""
    d = d.sort_values(["station", "date"]).copy()
    nxt_date = d.groupby("station")["date"].shift(-1)
    nxt_pm = d.groupby("station")["PM2.5"].shift(-1)
    ok = (nxt_date - d["date"]).dt.days == 1
    d["pm25_next"] = nxt_pm.where(ok)
    d["alert_next"] = (d["pm25_next"] > ALERT_THRESHOLD).astype(float).where(d["pm25_next"].notna())
    return d.reset_index(drop=True)


def city_daily(sd: pd.DataFrame) -> pd.DataFrame:
    """City-day table indexed by date: mean over the stations available that day."""
    cols = NUMERIC + ["night_noon_ratio"]
    c = sd.groupby("date")[cols].mean()
    c["n_stations"] = sd.groupby("date")["station"].nunique()
    c["month"] = c.index.month
    c["heating"] = _heating(c.index.to_series()).values
    return c


def build_all(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (station_daily, city_daily); cached as CSV in data/processed/."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ps, pc = PROCESSED / "station_daily.csv", PROCESSED / "city_daily.csv"
    if not force and ps.exists() and pc.exists():
        return (pd.read_csv(ps, parse_dates=["date"]), pd.read_csv(pc, parse_dates=["date"], index_col="date"))
    sd = add_next_day_target(daily_station(load_hourly()))
    cd = city_daily(sd)
    sd.to_csv(ps, index=False)
    cd.to_csv(pc)
    return sd, cd


def model_frame(sd: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for supervised next-day modelling: all inputs and the target present."""
    need = NUMERIC + ["night_noon_ratio", "pm25_next"]
    return sd.dropna(subset=need).reset_index(drop=True)


def temporal_split(md: pd.DataFrame, cutoff: str = TRAIN_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = md[md["date"] < cutoff].reset_index(drop=True)
    te = md[md["date"] >= cutoff].reset_index(drop=True)
    return tr, te
