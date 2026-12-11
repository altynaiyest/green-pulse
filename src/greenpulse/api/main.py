"""Green Pulse alert API.

Run:  uvicorn greenpulse.api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from greenpulse.model import AlertModel

DISCLAIMER = ("Valid only for locations with a working monitoring station. The model was not validated for "
              "districts without sensors, where errors are larger (see Model Card). Not a health advisory.")


class StationDay(BaseModel):
    """Today's daily means at one monitoring station (units as in the Beijing dataset)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "pm25": 180.0, "pm10": 210.0, "so2": 35.0, "no2": 90.0, "co": 2500.0, "o3": 15.0,
        "temp": -2.0, "pres": 1025.0, "dewp": -8.0, "rain": 0.0, "wspm": 1.1, "night_noon_ratio": 1.3}})

    pm25: float = Field(..., ge=0, le=1000, description="PM2.5, µg/m³")
    pm10: float = Field(..., ge=0, le=2000, description="PM10, µg/m³")
    so2: float = Field(..., ge=0, le=500, description="SO2, µg/m³")
    no2: float = Field(..., ge=0, le=500, description="NO2, µg/m³")
    co: float = Field(..., ge=0, le=20000, description="CO, µg/m³")
    o3: float = Field(..., ge=0, le=1000, description="O3, µg/m³")
    temp: float = Field(..., ge=-40, le=50, description="temperature, °C")
    pres: float = Field(..., ge=950, le=1060, description="pressure, hPa")
    dewp: float = Field(..., ge=-50, le=35, description="dew point, °C")
    rain: float = Field(0.0, ge=0, le=300, description="daily precipitation, mm")
    wspm: float = Field(..., ge=0, le=30, description="wind speed, m/s")
    night_noon_ratio: float = Field(1.0, ge=0, le=10, description="mean PM2.5 00-05h / 12-17h")


class Prediction(BaseModel):
    alert_probability: float
    alert: bool
    level: str
    threshold: float
    alert_definition: str
    model_version: str
    disclaimer: str


app = FastAPI(title="Green Pulse — next-day PM2.5 alert", version="1.0.0")


@lru_cache(maxsize=1)
def get_model() -> AlertModel:
    return AlertModel()


@app.get("/health")
def health():
    try:
        m = get_model()
        return {"status": "ok", "model_loaded": True, "model_version": m.version}
    except Exception as e:  # pragma: no cover - reported, not raised
        return {"status": "degraded", "model_loaded": False, "error": str(e)}


@app.post("/predict", response_model=Prediction)
def predict(day: StationDay):
    try:
        m = get_model()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"model unavailable: {e}") from e
    out = m.predict_one(day.model_dump())
    return {**out, "model_version": m.version, "disclaimer": DISCLAIMER}
