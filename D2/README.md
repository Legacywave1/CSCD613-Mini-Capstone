# D2 · Predicting healthcare expenditure bands

[Project overview](../README.md) · [Task checklist](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961571) · [Stage 2 notebook](D2_Medical_Expenditure_Preprocessing.ipynb) · [Open in Colab](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D2/D2_Medical_Expenditure_Preprocessing.ipynb)

**Assigned to bbnoni and cinccinati** · Stages 3 and 4 due 31 December 2026 at 8:00 pm GMT

Use 20 predictors to classify adult annual healthcare spending as Low, Medium or High. Compare how two definitions of these bands affect the result.

**Dataset:** MEPS 2022 Full-Year Consolidated File (HC-243), Agency for Healthcare Research and Quality (AHRQ)
**Task:** predict an adult's 2022 health care expenditure band (Low / Medium / High) from 20 demographic, socio-economic, insurance and health-status predictors
**Members:** Benoni Bright Okaikoi (22535477) · Darkwah Junior Oware (22586864)

## Stage 2 · Files

| File / folder | What it is |
|---|---|
| `D2_Medical_Expenditure_Preprocessing.ipynb` | Stage 2 notebook: loading, EDA, cleaning, missing values, outliers, split and CV, encoding and scaling, target binning, feature selection, summary |
| `D2_Medical_Expenditure_Preprocessing.html` | The same notebook with all outputs, readable in a browser without running it |
| `d2_pipeline.py` | Reusable code for Stage 3: cleaning, preprocessor, bin fitting, in-fold feature selector, `make_model_pipeline`. The notebook writes this file itself |
| `d2_results/` | Stage 2 outputs: bin edges per fold, class distributions, CV fold indices, feature-selection tables, fitted preprocessors, figures |

**Not in the repository:** the raw MEPS file (`h243dta.zip`) and the person-level outputs in `d2_local_data/`. The notebook downloads the raw file from AHRQ and recreates these files on every run (see *Data sharing* below).

## How to run

### Google Colab (recommended)
1. Open `D2_Medical_Expenditure_Preprocessing.ipynb` in Colab: **File → Open notebook → GitHub**, or upload the file to Google Drive and open it with Google Colaboratory.
2. **Runtime → Run all.** The first cell asks for Google Drive access. Review the requested access before mounting Drive. Outputs are saved in `My Drive/CSCD613_D2`.
3. The run takes under a minute. The notebook downloads the MEPS file (5.8 MB) from AHRQ and checks its SHA-256 digest.

### On your own computer
```bash
pip install numpy pandas scipy scikit-learn matplotlib joblib jupyter
jupyter notebook D2_Medical_Expenditure_Preprocessing.ipynb   # then Run All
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

Fixed random seed: 42.

## Data source
AHRQ, Medical Expenditure Panel Survey, *MEPS HC-243: 2022 Full Year Consolidated Data File*.
https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243
Data file: https://meps.ahrq.gov/data_files/pufs/h243/h243dta.zip (SHA-256 `7fc534de09eff5fd81facb74d61511d322ebe8bc45af7b75441204fcaf9fb454`)

## Leakage controls (brief, Section 3.2)
* An 80/20 stratified hold-out test set and stratified five-fold CV repeated twice are fixed before any fitted step.
* **Bin edges, imputation, Yeo-Johnson, scaling, one-hot encoding and feature selection are all fitted on the training part of each fold only.**
* **Feature selection runs inside each fold.** Mutual information (top 10) and L1-regularised multinomial logistic regression are a step in the model pipeline (`d2_pipeline.FoldFeatureSelector`), so they are refitted on every training fold. The validation fold never influences which variables are used. The stable 15-variable subset (chosen in ≥ 80% of folds) is reported for interpretation, and is used only for the single final model fitted on the full training set before the hold-out test.
* 291 expenditure, payment and use variables that make up `TOTEXP22` are excluded from the predictors.

## Pipeline example for Stage 3
```python
import d2_pipeline as d2
from sklearn.ensemble import RandomForestClassifier

# selected-feature workflow: selection refitted inside each training fold
pipe = d2.make_model_pipeline(RandomForestClassifier(random_state=d2.SEED), select="union")
# all-feature workflow
pipe_all = d2.make_model_pipeline(RandomForestClassifier(random_state=d2.SEED), select=None)

edges = d2.fit_bins(y_tr, "equal_frequency")        # or "log_kmeans"; fit on the training fold only
pipe.fit(X_tr, d2.apply_bins(y_tr, edges))
pred = pipe.predict(X_va)                           # compare with d2.apply_bins(y_va, edges)
```
Stage 3 will also model `TOTEXP22` as a continuous target (on the log scale) and map the predictions to the same bins, to compare continuous and binned prediction (brief, Section 3.1).

## Data sharing
MEPS public-use files are de-identified and free to download, but AHRQ's data-use terms forbid any attempt to identify individuals. To keep person-level records out of the shared repository, the cleaned extract and the ID-based split are written to `d2_local_data/` and excluded by `.gitignore`. Anyone who needs them can re-run the notebook.

## AI-use declaration
The code and text of this notebook were drafted with the assistance of Claude (Anthropic), an AI assistant.

## Stage 3 · Training plan

Compare multinomial logistic regression, k-nearest neighbours, decision tree, Random Forest and gradient boosting. Cross all 20 vs fold-selected features with quantiles vs log1p K-means (20 configurations). Learn three ordered bands inside every inner and outer training split. Save dollar thresholds and class counts. Compare balancing if skewed. Fit a separate continuous spending model and convert predictions back to dollars before assigning the same bands.

Use matching outer folds and comparable tuning budgets. Fit preprocessing, selection and any resampling within training splits. Tune with inner validation, then score each outer validation fold once. Record seeds, search spaces, chosen settings, selected inputs, fit time and inference time.

## Stage 4 · Evaluation plan

Report macro-F1, balanced accuracy, quadratic weighted kappa and MAE on ordered bin indices. Show both confusion matrices, distinguishing adjacent mistakes from Low–High errors. Explain why three bins are appropriate, compare balance and performance, and quantify information loss using the continuous benchmark and mapped predictions.

Report mean ± standard deviation and box or violin plots for fold scores. Rank the learners on a prespecified metric. Use Friedman with Nemenyi and a critical difference diagram, or Scott-Knott ESD. Use paired Wilcoxon tests for matched variants. Report effect sizes, p-values, Holm corrections where needed and limitations of dependent folds.

Choose one model using predictive quality, stability, statistical evidence, cost and interpretability. Include a feature explanation plot and a short recommendation for the report.

## Planned submissions

| Stage | Notebook | Evidence to save |
|---|---|---|
| 3 | `D2_Stage3_Model_Training.ipynb` | `results/stage3/` with configuration, tuning and fold tables |
| 4 | `D2_Stage4_Evaluation.ipynb` | `results/stage4/` with metrics, tests, figures and recommendation |

Keep individual predictions and split identifiers local. Record versions and run order. Link both commits on the task card, then move it to **Under Review** after a clean rerun.
