# D1 recommendation: one-year-ahead crop-yield forecasts (FAOSTAT Africa)

**Recommended model:** k-nearest neighbours regression, all features (8 inputs).
Final hyperparameters: {"n_neighbors": 46, "p": 2, "target": "log_change", "weights": "distance"}. Trained on 2005–2021.

## Evidence
* Rolling-origin nested validation (forecast years 2012–2021): MAE 543.2 ± 36.6 kg/ha, RMSE 1835 kg/ha, R² 0.977; persistence MAE 535.6 ± 41.8 kg/ha.
* Better than persistence in 3 of 10 forecast years (skill -1.4%).
* Untouched test years 2022–2024 (used once): MAE 428.6 kg/ha vs persistence 405.9; RMSE 1584 vs 1570; R² 0.984 vs 0.985.
* Strongest inputs (permutation importance on the test years): Yield_lag1, Area, log_Area_lag1, Item.

## Strongest operational baseline vs preferred ML model (lower is better)
| | Persistence | Random forest, selected inputs | k-NN, all inputs |
|---|---|---|---|
| Validation MAE (kg/ha) | 535.58 ± 41.8 | 541.54 ± 44.2 | 543.16 ± 36.6 |
| Validation RMSE (kg/ha) | 1926.7 | 1869.6 (Holm p = 0.297 vs persistence) | 1835.5 (Holm p = 0.039 vs persistence) |
| SD of MAE across years | 41.8 | 44.2 | 36.6 |
| Time per forecast year (tune + refit + forecast) | 0 s | 44 s | 36 s |

* **Persistence is the strongest operational baseline:** lowest MAE, no training, one input. Every deployed model must be checked against it.
* **Random forest (selected inputs) has the lowest learner MAE,** but only 1.62 kg/ha below k-NN, far under the 2% practical threshold (10.7 kg/ha); Nemenyi ties them.
* **k-NN is the preferred ML model** because it gives the only significant RMSE gain over persistence (-91.3 kg/ha vs -57.1 for the forest, not significant), the smallest year-to-year spread, and a faster end-to-end run with no yearly feature-selection step.
* **Trade-off:** k-NN gives up 7.6 kg/ha of typical error (not significant, within the practical threshold) to remove about 91 kg/ha of RMSE from large misses. Use it as a complement to persistence where big misses are costly.

## Trade-offs
* **Persistence is hard to beat.** Against last year's yield on the same forecast years the chosen model's MAE differs by +7.6 kg/ha (Holm p = 0.195) and its RMSE by -91.3 kg/ha (Holm p = 0.039). No learner beat persistence on typical (MAE) error; the better learners mainly reduce the large misses that dominate RMSE. Persistence should remain the operational benchmark, and the model is worth using only where large errors are costly.
* Ridge (MAE 577.5 kg/ha with the same inputs) is the fastest and fully interpretable but is significantly worse than persistence.
* In-fold feature selection kept 6–7 of 8 inputs and did not change accuracy meaningfully, so the simpler all-input pipeline is kept.

## Limitations
* Ten consecutive forecast years from expanding windows are dependent, so significance tests are optimistic; only three test years are available.
* FAOSTAT yields include estimated and imputed values (flags E and I); errors partly reflect reporting changes, not real yield changes.
* No weather, prices or input-use data: shocks such as droughts cannot be anticipated, which is where the largest errors occur.
* kg/ha errors are dominated by very high-yield crops (vegetables, sugar cane); small-yield staples matter as much for food security but weigh little in MAE.
* Possible bias: countries with more imputed data or shorter series are forecast mainly from persistence, and country effects can carry historical reporting differences.
