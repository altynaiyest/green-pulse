import numpy as np
import pandas as pd

from greenpulse.data import add_next_day_target, daily_station, haversine_km, station_density_table
from greenpulse.drift import check_drift, degrade, psi


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.lognormal(4, 0.7, 5000), rng.lognormal(4, 0.7, 5000)
    assert psi(a, b) < 0.02


def test_psi_and_ks_detect_calibration_drift():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"pm": rng.lognormal(4, 0.7, 3000)})
    cur = pd.DataFrame({"pm": degrade(ref["pm"].iloc[:1000], "gain", rng).values})
    rep = check_drift(ref, cur, ["pm"])
    assert rep.loc["pm", "psi"] > 0.1
    assert rep.loc["pm", "ks_p"] < 0.01


def test_stuck_sensor_is_alert():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"pm": rng.lognormal(4, 0.7, 3000)})
    cur = pd.DataFrame({"pm": degrade(pd.Series(rng.lognormal(4, 0.7, 60)), "stuck", rng).values})
    assert check_drift(ref, cur, ["pm"]).loc["pm", "status"] == "alert"


def test_haversine_known_distance():
    # Dongsi -> Tiantan are about 5 km apart
    assert 4 < haversine_km((39.929, 116.417), (39.886, 116.407)) < 6
    assert haversine_km((40.0, 116.0), (40.0, 116.0)) == 0


def test_sparse_group_is_the_suburban_stations():
    t = station_density_table()
    assert set(t.index[t["sparse"] == 1]) == {"Changping", "Dingling", "Huairou", "Shunyi"}


def _hourly(days=3, pm=100.0):
    idx = pd.date_range("2015-01-01", periods=24 * days, freq="h")
    df = pd.DataFrame({"datetime": idx, "station": "X", "hour": idx.hour})
    for c in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        df[c] = pm
    return df


def test_daily_aggregation_drops_incomplete_days_and_builds_target():
    h = _hourly(3)
    h.loc[h.index[24:44], "PM2.5"] = np.nan  # day 2: 4 valid hours; +12 interpolated (6 from each side) < 18
    d = add_next_day_target(daily_station(h))
    assert len(d) == 2                       # incomplete day removed
    assert d["pm25_next"].isna().all()       # day1 -> day3 is not "next day"; day3 has no successor


def test_alert_target_threshold():
    h = _hourly(2)
    h.loc[h.index[24:], "PM2.5"] = 200.0
    d = add_next_day_target(daily_station(h))
    assert d.iloc[0]["alert_next"] == 1.0
