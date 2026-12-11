---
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

**Performance (test year, 5 seeds, mean ± sd).** ROC-AUC 0.904 ± 0.001; PR-AUC 0.576 ± 0.012;
recall 0.585 ± 0.019; precision 0.573 ± 0.014; base rate of alerts
12.7 %. Recall is near zero in April–July, when alerts are rare.

**Fairness.** Group = sensor density (4 suburban "sparse" stations vs. 8 urban). At monitored stations the alert
model misses more alerts in sparse areas (FNR gap +0.083 [-0.029, +0.188], interval includes 0).
When a district has **no** sensor and must be estimated from neighbours, the error is clearly larger in sparse
areas: MAE gap +3.5 [+2.8, +4.2] µg/m³, and +5.2 [+3.8, +6.9] µg/m³ in the
heating season. Proxy: NO2 identifies sparse areas (AUC 0.73). Mitigation tested:
lower alert threshold in sparse areas (δ = 10 µg/m³) closes the missed-alert gap at
the cost of more false alarms (0.021 → 0.031).

**Who could be harmed.** Residents of suburban districts, who may receive no warning on smog days (people with
asthma, children, elderly people). Also everyone if a degraded sensor feeds the model (a stuck sensor reduced
recall to 0.05 in simulation).

**Monitoring.** PSI + KS on every input against the same calendar months of the training data; neighbour-ratio
check to separate sensor faults from real changes; monthly recall/precision with 1-day-delayed labels; rollback
triggers and steps in the README.

**Caveats.** One city, one test year; coordinates approximate; synthetic data were evaluated but **not** used in
the served model because they did not improve PR-AUC.

**Would I sign it?** Yes, for monitored stations only and with the disclaimer that the API returns with every
prediction. I would not sign it for city-wide alerts, because the blind spot in sparse districts is
measured, not random, and not yet fixed.
