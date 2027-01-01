# D1 · Forecasting crop yield in Africa

[Project overview](../README.md) · [Board card](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362959925) · [Evaluation evidence](results/stage4/recommendation.md)

**Corrections** · MichaelKwabena and ekowdb

Last year’s yield gave the lowest mean absolute error (MAE) at **535.58 kg/ha**. Selected-feature Random Forest scored 541.54 and all-input k-NN scored 543.16. The team chose k-NN as the learned model because its validation RMSE was lower and MAE varied less across years than for the selected forest. Persistence also beat k-NN on 2022–2024 test MAE (405.9 vs 428.6 kg/ha). Use persistence as the practical benchmark. The [updated evaluation](https://github.com/skadjei/CSCD613-Mini-Capstone/commit/5d7012c) documents the choice. Confirm the submission links and checklist on the board.

| Run in order | Prepare | Train | Evaluate |
|---|---|---|---|
| GitHub | [Stage 2](D1_Crop_Yield_Preprocessing.ipynb) | [Stage 3](D1_Stage3_Model_Training.ipynb) | [Stage 4](D1_Stage4_Evaluation.ipynb) |
| Colab | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D1/D1_Crop_Yield_Preprocessing.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D1/D1_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D1/D1_Stage4_Evaluation.ipynb) |

Use the setup instructions below for data, local modules and saved files. Colab opens the notebook only.

Predict annual yield from past observations, country and crop. Compare each model against simply repeating last year’s yield.

Predict annual yield in kg/ha for each country and crop, one year ahead. The eight inputs are country, crop, year, last year's yield, yield trend, three-year yield volatility, previous log harvested area and its growth. Current production and harvested area would reveal the target and are excluded.

## Stage 2 · Run from a clean environment

1. Download the notebook and upload it to Google Colab, or start Jupyter from this folder. In Colab, the notebook mounts Google Drive and writes to `MyDrive/CSCD613_D1`. Use a fresh folder to avoid mixing earlier outputs with this run.
2. Install the dependencies below if needed. Restart the kernel and run all cells in order. The notebook writes `d1_pipeline.py` into the working directory before importing it.
3. The notebook downloads the [FAO Africa archive](https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_Africa.zip) automatically. For offline use, put `Production_Crops_Livestock_E_Africa.zip` in the working directory. The notebook compares the archive checksum with the original release. Updated data can change the results.

```bash
python -m pip install numpy pandas scikit-learn matplotlib joblib jupyterlab
python -m jupyter lab
```

Source: FAO, FAOSTAT Crops and Livestock Products (QCL), Africa, CC BY 4.0. History starts in 2000. Modelling starts in 2005. Fixed seed 42 controls sampling, forests and permutations.

## What changed in Stage 2

The evaluation repeats a one-year forecast at ten successive dates. The first block covers 2012–2016 and the second 2017–2021. Each training period begins in 2005. Shuffling years could expose a validation yield through a later training row's lag. This rolling-origin design adapts the repeated cross-validation requirement to time-ordered data. Overlapping training windows mean the scores are dependent.

For a 2020 forecast, the selector uses 2005–2018 for correlations and forest fitting and 2019 to measure permutation importance. The prediction pipelines then train on 2005–2019. Only the scoring step uses 2020 outcomes. This process starts again for each forecast year.

- Retain a predictor if its absolute correlation or correlation ratio reaches 0.10, or if shuffling raises inner-year MAE by at least 1%.
- Compare Ridge and Random Forest with all eight predictors and each fold's own subset. Include last year's yield as a baseline. The 40-tree forests are preliminary checks.
- Report selection frequencies after evaluation. Never use the pooled ranking to choose inputs for those same folds.

## Reusing the training history

Check `d1_results/` for the fold calendar, 80 predictor decisions, stability counts and 50 preliminary score rows. The unscaled panel stays local. For hyperparameter tuning, call `select_features` on each inner training period and refit preprocessing from scratch. Reserve 2022–2024 for final one-year-ahead model testing, assuming previous-year observations become available before each forecast.

The reviewer should rerun the notebook, check that every inner year precedes its forecast year and compare the aggregate CSVs. Stage 3 contains 100 tuned evaluations and ten persistence forecasts. The original notebook credits Claude. OpenAI Codex assisted with these corrections and documentation.

## Verified run

Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2 and joblib 1.6.0. Compare the generated files with the [published aggregate results](results/). Six predictors passed in all ten folds. Area growth passed in three. Persistence had the lowest preliminary mean absolute error at 535.6 kg/ha. The five tuned learners still need to be compared.

## Stages 3 and 4 · Files

| File / folder | What it is |
|---|---|
| `D1_Stage3_Model_Training.ipynb` / `.html` | **Stage 3**: rerun of the Stage 2 pipeline, experiment record, in-fold selection audit, nested rolling-origin tuning of five learners (all vs selected inputs) plus persistence, integrity checks and run log |
| `d1_models.py` | Stage 3/4 code: data rebuild, `YieldRegressor` (forecasts in kg/ha; tuned target form level vs log change), chronological inner splits, nested random search, learners and search spaces. Written by the Stage 3 notebook |
| `results/stage3/` | Experiment record, split procedure and seeds, configuration table, search spaces, selection by year (filter and permutation), selection frequency and Jaccard stability, fold scores (110 rows), tuned settings, timing, integrity checks, run log |
| `D1_Stage4_Evaluation.ipynb` / `.html` | **Stage 4**: metrics (mean ± SD), box plots, year-by-year comparison with persistence, residuals and predicted vs actual, errors by crop and year, Friedman + Nemenyi with CD diagrams, Wilcoxon tests with Cliff's delta and Holm, model choice, test years 2022–2024, permutation importance, recommendation |
| `results/stage4/` | Stage 4 tables and figures, final model specification, test scores and `recommendation.md` |

**Not in the repository:** the FAOSTAT zip, the unscaled panel and the individual forecasts (`d1_local/`, excluded by `.gitignore`). They are recreated by running the notebooks.

## Stages 3 and 4 · How to run

Run the notebooks **in order, in the same folder**: Stage 2 → Stage 3 → Stage 4. Stage 3 imports `d1_pipeline.py` and checks the Stage 2 fold calendar in `results/` (or `d1_results/` after a fresh Stage 2 run). Stage 4 reads `results/stage3/` and the local forecasts in `d1_local/`.

| Notebook | Run time (8-core laptop) | Notes |
|---|---|---|
| Stage 3 | about 1.5 hours (longer on Colab) | Saves each forecast year as it finishes and resumes after an interruption |
| Stage 4 | about 3 minutes | Tunes the chosen model once on 2005–2021 and scores 2022–2024 once |

In Colab, both notebooks work in `MyDrive/CSCD613_D1`, like Stage 2. Stage 4 needs the `d1_local/` forecasts written by Stage 3 in that folder.

Versions used for Stages 3–4: Python 3.9.6, NumPy 2.0.2, pandas 2.3.3, SciPy 1.13.1, scikit-learn 1.6.1, matplotlib 3.9.4, joblib 1.5.3. Stage 2 was verified with scikit-learn 1.10; with 1.6.1 the selector's permutation step flips `Area_growth` (at the 1% threshold) in 2 of 80 variable-years. This is recorded in `results/stage3/run_log.csv`.

### Seeds and splits
| Step | Procedure |
|---|---|
| Outer folds | Rolling origin: forecast each year 2012–2021 from 2005 to the previous year (identical for all learners and variants) |
| Inner tuning | Inside each training period, validate on each of its last three years, training on earlier years |
| Selection | `select_features` refitted for every inner and outer year on earlier years only (filter on all but the last year, permutation on the last) |
| Search | `ParameterSampler(n_iter=15, random_state=42 + fold)`; primary metric MAE in kg/ha (lower is better) |
| Seeds | 42 for learners, the selector's forest and permutations |
| Test | 2022–2024, used once in Stage 4 after model selection |

## Stages 3 and 4 · Results in brief

* **Five learners** (Ridge, k-NN, decision tree, random forest, gradient boosting) were tuned with all eight inputs and with in-fold selected inputs (10 configurations), plus persistence. Every learner chose to forecast the log change from last year's yield.
* **Persistence was not beaten on MAE.** Persistence scored 535.6 ± 41.8 kg/ha. The best learners, random forest (541.5–543.4) and k-NN (542.6–543.2), were not significantly different from it. Ridge and the decision tree were significantly worse.
* **The learners reduced large misses.** k-NN's RMSE was 91 kg/ha lower than persistence (Holm p = 0.039).
* **Baseline vs preferred model.** Validation MAE (lower is better): persistence 535.58, random forest with selected inputs 541.54, k-NN with all inputs 543.16 kg/ha. Persistence is the strongest operational baseline. Random forest has the lowest learner MAE, but only 1.6 kg/ha below k-NN (well under the 2% practical threshold, and Nemenyi ties them). k-NN is preferred for its RMSE (the only significant gain over persistence: 1,835 vs 1,927 kg/ha; the forest's 1,870 is not significant), its stability (lowest SD across years, 36.6 kg/ha) and its runtime (about 36 s per forecast year against 44 s for the forest, with no yearly selection step). See Stage 4, Section 9.1, and `results/stage4/recommendation.md`.
* **Selection showed no clear performance advantage.** In-fold selection kept 6–7 of the 8 inputs (Year never).
* **Chosen model:** k-NN regression, all inputs, log-change target. On the test years 2022–2024 its MAE was 428.6 kg/ha against 405.9 for persistence, so last year's yield remains the benchmark to beat.

## Sources
* FAO (2025). *FAOSTAT: Crops and livestock products (QCL)*, Africa bulk download. CC BY 4.0. https://www.fao.org/faostat/
* Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7, 1–30.
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6, 65–70.
* Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions. *Psychological Bulletin*, 114, 494–509.
* Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.

## AI assistance
Stage 2 credits Claude and OpenAI Codex (see above). Stages 3–4 were prepared with the help of Benoni Okaikoi (D2) and drafted with the assistance of Claude (Anthropic), an AI assistant. To be listed in the report appendix. No private records, identifiers or credentials are stored in this folder.
