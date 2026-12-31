# D1 recommendation: one-year-ahead crop-yield forecasts (FAOSTAT Africa)

**Recommended model:** k-nearest neighbours regression, all features (8 inputs).
Final hyperparameters: {"n_neighbors": 46, "p": 2, "target": "log_change", "weights": "distance"}. Trained on 2005–2021.

## Evidence
* Rolling-origin nested validation (forecast years 2012–2021): MAE 543.2 ± 36.6 kg/ha, RMSE 1835 kg/ha, R² 0.977; persistence MAE 535.6 ± 41.8 kg/ha.
* Better than persistence in 3 of 10 forecast years (skill -1.4%).
* Untouched test years 2022–2024 (used once): MAE 428.6 kg/ha vs persistence 405.9; RMSE 1584 vs 1570; R² 0.984 vs 0.985.
* Strongest inputs (permutation importance on the test years): Yield_lag1, Area, log_Area_lag1, Item.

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
