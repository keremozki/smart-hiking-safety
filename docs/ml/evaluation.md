# Forecast correction: evaluation report

Model version 2026-12-05, trained on 60 FMI stations, data before 2025-12-01. Test = the 12 months from 2025-12-01, at stations held out of training (5-fold by station).

| Target | Stations | Variant | MAE | Bias | RMSE | Danger gusts caught (POD) | False alarms (FAR) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wind gusts (m/s) | all stations | raw forecast | 1.539 | -0.278 | 2.187 | 0.372 | 0.327 |
| Wind gusts (m/s) | all stations | linear correction | 1.383 | -0.126 | 1.909 | 0.463 | 0.261 |
| Wind gusts (m/s) | all stations | ML correction | 1.302 | -0.093 | 1.768 | 0.548 | 0.25 |
| Wind gusts (m/s) | fell stations | raw forecast | 3.953 | -3.791 | 4.814 | 0.123 | 0.073 |
| Wind gusts (m/s) | fell stations | linear correction | 2.977 | -0.441 | 3.701 | 0.431 | 0.295 |
| Wind gusts (m/s) | fell stations | ML correction | 2.098 | -0.436 | 2.834 | 0.546 | 0.198 |
| Mean wind (m/s) | all stations | raw forecast | 1.221 | -0.524 | 1.886 |  |  |
| Mean wind (m/s) | all stations | linear correction | 1.101 | -0.073 | 1.581 |  |  |
| Mean wind (m/s) | all stations | ML correction | 1.053 | -0.011 | 1.457 |  |  |
| Mean wind (m/s) | fell stations | raw forecast | 4.137 | -4.035 | 4.912 |  |  |
| Mean wind (m/s) | fell stations | linear correction | 2.848 | -0.3 | 3.509 |  |  |
| Mean wind (m/s) | fell stations | ML correction | 1.892 | -0.014 | 2.559 |  |  |
| Temperature (C) | all stations | raw forecast | 0.664 | +0.016 | 1.07 |  |  |
| Temperature (C) | all stations | linear correction | 0.628 | -0.028 | 0.999 |  |  |
| Temperature (C) | all stations | ML correction | 0.595 | +0.012 | 0.944 |  |  |
| Temperature (C) | fell stations | raw forecast | 1.217 | -1.054 | 1.777 |  |  |
| Temperature (C) | fell stations | linear correction | 0.91 | -0.06 | 1.395 |  |  |
| Temperature (C) | fell stations | ML correction | 0.693 | -0.187 | 1.034 |  |  |

Danger gust = observed hourly max gust >= 15.0 m/s. POD = share of those hours the forecast also put at or above the threshold; FAR = share of forecast danger hours that did not happen.

Gust 10-90% band coverage on the test year: 76.5% (ideal 80%; final model, so stations were seen but the year was not).

Limits: trained on short-lead archived forecasts, so errors that grow with lead time are not learned; stations are valleys, villages and a few fell tops, so terrain far outside their range is flagged as low confidence in the app.

![MAE comparison](mae_comparison.png)

![Gust scatter](gust_scatter_fell.png)