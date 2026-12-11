# Green Pulse — air-quality regimes, rare smog episodes and the sensor blind spot

Machine Learning II (SFT6540) · RK2 final project · Variant 6 · Естайқызы Алтынай

> **Thesis.** *Where there are no sensors, the model is blind, and the blind spot is not random.*

Data: [Beijing Multi-Site Air-Quality Data](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
(UCI #501, CC BY 4.0) — hourly PM2.5, PM10, SO2, NO2, CO, O3 and weather from 12 public monitoring stations,
2013-03-01 … 2017-02-28. Public and aggregated; it contains no personal data.

| Stage | Where | What |
|---|---|---|
| 1 Unsupervised | `notebooks/01_eda_clustering.ipynb` | EDA; K-Means + GMM; PCA + UMAP (+ t-SNE); k by silhouette / Davies–Bouldin / Calinski–Harabasz / BIC; 20-bootstrap ARI; regime profiles; null-model trap |
| 2 Generative | `notebooks/02_generative.ipynb` | VAE (β-sweep) vs WGAN-GP; latent plot + interpolation; mode-collapse tests; C2ST quality metric; TSTR; DCR privacy; augmentation vs SMOTE |
| 3 Ethics & bias | `notebooks/03_fairness.ipynb` | leave-one-station-out "no-sensor" simulation; MAE and missed-alert gaps with 95 % CIs; permutation test; density × heating-season subgroup; proxy feature; threshold mitigation + trade-off curve |
| 4 MLOps | `src/greenpulse/api`, `Dockerfile`, `.github/workflows/ci.yml`, `scripts/train.py`, `notebooks/04_mlops_drift.ipynb` | FastAPI `/predict` + `/health`, Pydantic validation, Docker, pytest, CI, MLflow, sensor-degradation drift (PSI + KS) |
| 5 Capstone | `reports/report.pdf` | Google Flu Trends case study, essay *My project in 2030* |

Model Card: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) (also `reports/model_card.pdf`).
Report: `reports/report.pdf`. All numbers in it are read from `reports/metrics/*.json`, which the notebooks write.

## Repository layout

```
data/raw/            PRSA2017 zip from UCI (8 MB, committed for reproducibility)
data/processed/      derived tables (re-created automatically)
src/greenpulse/      data.py, clustering.py, generative.py, fairness.py, drift.py, model.py, api/main.py
notebooks/           01..04 as .ipynb (executed) and .py (jupytext source, easy to diff)
scripts/             train.py (MLflow), build_report.py
models/              alert_model.joblib (+ versioned copies), reference_inputs.csv.gz for drift
tests/               pytest: API + data + drift
reports/             report.pdf, model_card.pdf, figures/, metrics/*.json
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 1. re-run all analyses (about 40 min on a 2-core CPU); every notebook fixes its seeds
cd notebooks
for nb in 01_eda_clustering 02_generative 03_fairness; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=4000 $nb.ipynb
done
cd ..

# 2. train the service model (5 seeds logged to MLflow in ./mlflow.db, seed 0 saved)
python scripts/train.py --version v1
mlflow ui --backend-store-uri sqlite:///mlflow.db# optional: browse runs at http://localhost:5000

# 3. drift notebook (needs the model from step 2)
jupyter nbconvert --to notebook --execute --inplace notebooks/04_mlops_drift.ipynb

# 4. report and model card from reports/metrics/*.json (needs pandoc + xelatex)
python scripts/build_report.py

# 5. tests and lint
pytest -q
ruff check src tests scripts

# 6. API locally
PYTHONPATH=src uvicorn greenpulse.api.main:app --reload
# or in Docker
docker build -t green-pulse:v1 .
docker run -p 8000:8000 green-pulse:v1
```

Example request:

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "pm25":180,"pm10":210,"so2":35,"no2":90,"co":2500,"o3":15,
  "temp":-2,"pres":1025,"dewp":-8,"rain":0,"wspm":1.1,"night_noon_ratio":1.3}'
```

Response: alert probability for tomorrow, `alert` (true/false at the 0.35 threshold), level
(`low` / `elevated` / `high`), model version, and a disclaimer that the model is valid only at monitored locations.
Interactive docs: `http://localhost:8000/docs`.

## Demo (up to 2 minutes)

Suggested screen recording: `docker run -p 8000:8000 green-pulse:v1` → open `http://localhost:8000/docs` →
`GET /health` → `POST /predict` with the smog-day example above (high alert) → the same request with
`"pm25": 20, "wspm": 4.5` (low) → a request with `"pm25": -5` to show the 422 validation error.

## CI (GitHub Actions)

`lint` (ruff) → `test` (pytest against the committed model, then a full re-train from raw data and the API tests
again) → `build` (docker build + container smoke test on `/health` and `/predict`).
What CI does **not** check: statistical quality of a new model on fresh data, fairness gaps, and drift —
those are checked by the notebooks / monitoring, not by unit tests.

## Monitoring

`src/greenpulse/drift.py`: PSI (quantile bins of the reference) + two-sample KS test per input feature.
Status `alert` when PSI ≥ 0.25 **and** KS p < 0.01; `warn` when either fires.
Rules learned in `04_mlops_drift.ipynb`:

1. Always compare with the **same calendar months** of the reference (otherwise winter looks like drift).
2. When an alert fires, first check the **neighbour ratio** (station / median of other stations):
   one station moved → sensor fault; all moved → real change in the inputs. The ratio's alert threshold
   still needs calibration: in the simulation a single-station fault gave ratio-PSI ≈ 7.7 and a city-wide
   rise ≈ 1.0, so both exceed the generic 0.25 cut-off.
3. Track monthly recall/precision with the 1-day-delayed labels to catch concept drift.

## Rollback plan

Every trained model is saved twice: `models/alert_model_<version>.joblib` (immutable) and
`models/alert_model.joblib` (the one served). Each Docker image is tagged with the model version and the git SHA.
MLflow keeps the parameters and metrics of every run.

Rollback triggers: `/health` not `ok`; error rate > 1 %; monthly recall drops > 10 points below the
Model Card value; a fairness gap in the monthly report outside the Model Card interval.

Steps:
1. **Container rollback (minutes):** redeploy the previous image tag
   `docker run -p 8000:8000 green-pulse:<previous-tag>`.
2. **Model-only rollback (no rebuild):** point the service at the previous bundle
   `docker run -e MODEL_PATH=/app/models/alert_model_v1.joblib -p 8000:8000 green-pulse:<tag>`.
3. **Code rollback:** `git revert <commit>` → CI rebuilds and tests the image.
4. After rollback: compare the MLflow runs of both versions, write a short incident note, and only
   re-deploy the new model after it passes the tests **and** a back-test on the latest labelled month.

If one station's sensor is flagged as faulty, the service keeps running; predictions for that station
are suspended (no rollback needed).

## Reproducibility

Seeds 0–4 are used everywhere a result depends on randomness, and results are reported as mean ± sd over
the 5 runs; fairness gaps get 95 % bootstrap intervals (2,000 day-block resamples). Train period
2013-03 … 2016-02, test period 2016-03 … 2017-02 for every supervised result.
Python 3.13. Library versions of the service are pinned in `requirements-api.txt`; the model was trained with
scikit-learn 1.9.1 (a pickled model must be loaded with the same scikit-learn version).

## Use of AI tools

This project was developed with the help of an AI assistant (Claude, Anthropic). The assistant generated
the initial project structure, most of the code in `src/` and the notebooks, the tests and CI configuration,
and a first draft of the report text. I chose the variant and dataset together with the course
requirements, ran all notebooks, checked the results and figures, and I am responsible for every claim
in the report.

<!-- Before submitting: add below what you changed, re-checked or rewrote yourself, e.g.
"I rewrote sections X and Y of the report, changed …, and re-ran …". -->
