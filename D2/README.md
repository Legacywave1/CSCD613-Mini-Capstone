# D2 · Predicting annual healthcare spending bands

[Project overview](../README.md) · [Board card](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961571) · [Evaluation evidence](results/stage4/recommendation.md)

**Done** · bbnoni and cinccinati

Gradient boosting with all 20 predictors and log-transformed K-means bands reached **0.570 validation macro-F1** and 0.575 on the holdout. The final cut points were approximately $25 and $2,474. Low includes zero and small positive spending. Interpret any “non-user” references in the original outputs as the Low band. Fold-specific cut points vary.

| Run in order | Prepare | Train | Evaluate |
|---|---|---|---|
| GitHub | [Stage 2](D2_Medical_Expenditure_Preprocessing.ipynb) | [Stage 3](D2_Stage3_Model_Training.ipynb) | [Stage 4](D2_Stage4_Evaluation.ipynb) |
| Colab | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D2/D2_Medical_Expenditure_Preprocessing.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D2/D2_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D2/D2_Stage4_Evaluation.ipynb) |

Use the setup instructions below for data, local modules and saved files. Colab opens the notebook only.

**Dataset:** MEPS 2022 Full-Year Consolidated File (HC-243), Agency for Healthcare Research and Quality (AHRQ)
**Task:** predict an adult's 2022 health care expenditure band (Low / Medium / High) from 20 demographic, socio-economic, insurance and health-status predictors
**Members:** Benoni Bright Okaikoi (22535477) · Darkwah Junior Oware (22586864)

## Files

| File / folder | What it is |
|---|---|
| `D2_Medical_Expenditure_Preprocessing.ipynb` / `.html` | **Stage 2**: loading, EDA, cleaning, missing values, outliers, split and CV, encoding and scaling, target binning, feature selection |
| `d2_pipeline.py` | Stage 2 reusable code: cleaning, preprocessor, bin fitting, in-fold feature selector, `make_model_pipeline`. Written by the Stage 2 notebook |
| `d2_results/` | Stage 2 aggregate outputs: bin edges per fold, class distributions, CV fold indices, feature-selection tables, fitted preprocessors, figures |
| `D2_Stage3_Model_Training.ipynb` / `.html` | **Stage 3**: five algorithms tuned with nested CV (equal budget) under 2 binnings × all vs selected features, plus regress-then-bin |
| `d2_models.py` | Stage 3/4 reusable code: `BinnedClassifier`, `BinnedRegressor`, scorers, algorithms and search spaces. Written by the Stage 3 notebook |
| `results/stage3/` | Stage 3 outputs: experiment record and split procedure, bin edges and class counts per split, configuration table, search spaces, fold-level results for all 220 tuned models, tuned hyperparameters, untreated vs balanced refits, feature-selection audit (frequency, Jaccard), timing, integrity checks and run log |
| `D2_Stage4_Evaluation.ipynb` / `.html` | **Stage 4**: metrics (mean ± SD), box plots, Friedman + Nemenyi with CD diagrams, Wilcoxon tests with Cliff's delta and Holm correction, binning, balancing and continuous-vs-binned comparisons, adjacent vs far errors, best-model choice, hold-out test, permutation importance, recommendation |
| `results/stage4/` | Stage 4 tables and figures: metric definitions, mean ± SD metrics, box plots, confusion matrices, Friedman/Nemenyi and CD diagrams, Wilcoxon tests (all vs selected, binning, untreated vs balanced, continuous vs binned), cut points, adjacent vs far errors, model-selection table, final model specification, test scores, permutation importance and `recommendation.md` |

Each `.html` file is the notebook with all outputs, readable in a browser without running it.

**Not in the repository:** the raw MEPS file (`h243dta.zip`) and the person-level outputs in `d2_local_data/`. The notebook downloads the raw file from AHRQ and recreates these files on every run (see *Data sharing* below).

## How to run
Run the three notebooks **in order, in the same folder**: Stage 3 imports `d2_pipeline.py` and reads `d2_results/`, and Stage 4 reads `results/stage3/` and imports `d2_models.py`.

| Notebook | Run time (8-core laptop) | Notes |
|---|---|---|
| Stage 2 | under 1 minute | Downloads the MEPS file (5.8 MB) from AHRQ and checks its SHA-256 digest |
| Stage 3 | about 40–70 minutes (longer on free Colab, 2 cores) | Saves each fold to `results/stage3/fold_results.csv`; if the session stops, re-running resumes. If that file is already present (as in the repository), the notebook loads it instead of retraining |
| Stage 4 | about 3–5 minutes | Tunes the final model once on the full training set, then uses the hold-out test set once |

### Google Colab (recommended)
1. Open the notebook in Colab: **File → Open notebook → GitHub**, or upload it to Google Drive and open it with Google Colaboratory.
2. **Runtime → Run all.** The first cell asks for Google Drive access. Allow it, and tick **Select all** on the consent screen. All three notebooks work in `My Drive/CSCD613_D2`, so put `d2_pipeline.py`, `d2_models.py` and the results folders there (or run the notebooks in order to create them).

### On your own computer
```bash
pip install numpy pandas scipy scikit-learn matplotlib joblib jupyter
jupyter notebook   # open each notebook in order, then Run All
```
Internet access is needed on the first run, to download the data.

## Dependencies
Python ≥ 3.9 and the libraries below. The versions are the ones used for the documented run; newer versions should work.

| Library | Version used |
|---|---|
| numpy | 2.0.2 |
| pandas | 2.3.3 |
| scipy | 1.13.1 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.9.4 |
| joblib | 1.5.3 |

### Seeds and splits
| Step | Procedure and seed |
|---|---|
| Hold-out test | 80/20 `train_test_split`, stratified on spending deciles, `random_state=42` |
| Outer CV | `RepeatedStratifiedKFold(5, 2, random_state=42)` on the training set; the same 10 folds for every learner and variant (indices in `d2_results/cv_folds.csv.gz`) |
| Inner CV (tuning) | `StratifiedKFold(3, shuffle=True, random_state=42 + outer fold)` |
| Random search | `RandomizedSearchCV(n_iter=15, random_state=42 + outer fold)`, primary metric macro-F1 |
| Models, K-means, selectors | `random_state=42` |

Full details: `results/stage3/split_procedure.json` and `results/stage3/experiment_record.json`.

## Data source
AHRQ, Medical Expenditure Panel Survey, *MEPS HC-243: 2022 Full Year Consolidated Data File*.
https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243
Data file: https://meps.ahrq.gov/data_files/pufs/h243/h243dta.zip (SHA-256 `7fc534de09eff5fd81facb74d61511d322ebe8bc45af7b75441204fcaf9fb454`)

## Leakage controls (brief, Section 3.2)
* An 80/20 stratified hold-out test set and repeated stratified 5 × 2-fold CV are fixed before any fitted step.
* **Bin edges, imputation, Yeo-Johnson, scaling, one-hot encoding and feature selection are all fitted on the training part of each fold only.**
* **Feature selection runs inside each fold.** Mutual information (top 10) and L1-regularised multinomial logistic regression are a step in the model pipeline (`d2_pipeline.FoldFeatureSelector`), so they are refitted on every training fold. The validation fold never influences which variables are used. The stable 15-variable subset (chosen in ≥ 80% of folds) is reported for interpretation, and is used only for the single final model fitted on the full training set before the hold-out test.
* 291 expenditure, payment and use variables that make up `TOTEXP22` are excluded from the predictors.

## Stage 3–4 results in brief
* **Five algorithms** (multinomial logistic regression, k-NN, random forest, gradient boosting, MLP) were tuned with nested CV: 15 random draws × 3 inner folds inside each of the 10 outer folds, the same budget for every algorithm. They were run on 20 configurations (× 2 binnings × all vs selected features), plus regress-then-bin.
* **CV macro-F1 0.546–0.570.** Friedman tests were significant in all blocks. k-NN was significantly worst; LR, GB, MLP and RF were not separated by the statistical tests in most blocks.
* **In-fold selection** (about 16 of 20 variables) made no significant difference. K-means bins gave significantly lower ordinal error. Regress-then-bin was significantly worse than classifying directly.
* **Best model:** gradient boosting, log1p + K-means bins, all features. Hold-out test: macro-F1 0.575, balanced accuracy 0.564, QWK 0.521, accuracy 61.3%. Main drivers: insurance, age, chronic conditions.

**Leakage control in Stages 3–4.** `d2_models.BinnedClassifier` learns the bin edges inside `fit()`, so edges, preprocessing, selection and tuning are refitted in every inner and outer training split. The hold-out test set is used once, in Stage 4.

## Sources
* AHRQ (2024). *MEPS HC-243: 2022 Full Year Consolidated Data File*. Agency for Healthcare Research and Quality, Rockville, MD.
* Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30 (Friedman, Nemenyi, CD diagrams).
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
* Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions. *Psychological Bulletin*, 114(3), 494–509; thresholds from Romano et al. (2006).
* Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

## Data sharing
MEPS public-use files are de-identified and free to download, but AHRQ's data-use terms forbid any attempt to identify individuals. To keep person-level records out of the shared repository, the cleaned extract and the ID-based split are written to `d2_local_data/` and excluded by `.gitignore`. Anyone who needs them can re-run the notebook.

## AI-use declaration
The code and text of these notebooks and this README were drafted with the assistance of Claude (Anthropic), an AI assistant, and reviewed by the team. To be listed in the report appendix.

**Not in the repository:** private records, person identifiers, individual predictions and credentials.
