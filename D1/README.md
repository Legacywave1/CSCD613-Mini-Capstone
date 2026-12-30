# D1 · Forecasting crop yield in Africa

[Project overview](../README.md) · [Task checklist](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362959925) · [Stage 2 notebook](D1_Crop_Yield_Preprocessing.ipynb) · [Open in Colab](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D1/D1_Crop_Yield_Preprocessing.ipynb)

**Assigned to MichaelKwabena** · Stages 3 and 4 due 31 December 2026 at 8:00 pm GMT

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

The reviewer should rerun the notebook, check that every inner year precedes its forecast year and compare the aggregate CSVs. Stage 3 still requires five tuned learners. The original notebook credits Claude. OpenAI Codex assisted with these corrections and documentation.

## Verified run

Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2 and joblib 1.6.0. Compare the generated files with the [published aggregate results](results/). Six predictors passed in all ten folds. Area growth passed in three. Persistence had the lowest preliminary mean absolute error at 535.6 kg/ha. The five tuned learners still need to be compared.

## Stage 3 · Training plan

Use the unscaled panel and [pipeline](d1_pipeline.py). Train Ridge, k-nearest neighbours, decision tree, Random Forest and gradient boosting regressors. Use earlier years for inner tuning, including the inner permutation check. Refit for each annual forecast from 2012 to 2021. Compare all eight inputs with the fold-specific subset (10 configurations) plus persistence. Keep 2022–2024 for final one-year-ahead testing.

Use matching outer folds and comparable tuning budgets. Fit preprocessing, selection and any resampling within training splits. Tune with inner validation, then score each outer validation fold once. Record seeds, search spaces, chosen settings, selected inputs, fit time and inference time.

## Stage 4 · Evaluation plan

Report MAE and RMSE in kg/ha, R² and adjusted R² with the predictor count. Plot residuals and predicted versus actual yield. Compare errors with persistence by year and crop. Discuss dependence between overlapping training windows.

Report mean ± standard deviation and box or violin plots for fold scores. Rank the learners on a prespecified metric. Use Friedman with Nemenyi and a critical difference diagram, or Scott-Knott ESD. Use paired Wilcoxon tests for matched variants. Report effect sizes, p-values, Holm corrections where needed and limitations of dependent folds.

Choose one model using predictive quality, stability, statistical evidence, cost and interpretability. Include a feature explanation plot and a short recommendation for the report.

## Planned submissions

| Stage | Notebook | Evidence to save |
|---|---|---|
| 3 | `D1_Stage3_Model_Training.ipynb` | `results/stage3/` with configuration, tuning and fold tables |
| 4 | `D1_Stage4_Evaluation.ipynb` | `results/stage4/` with metrics, tests, figures and recommendation |

Keep individual predictions and split identifiers local. Record versions and run order. Link both commits on the task card, then move it to **Under Review** after a clean rerun.
