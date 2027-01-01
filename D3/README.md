# D3 · Predicting readmission within 30 days

[Project overview](../README.md) · [Board card](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961799) · [Evaluation evidence](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/README.md)

**Under Review** · skadjei and yoselorm

The original 30 configurations covered five learners. Random Forest led Stage 3 with average precision (AP) of 0.2221. The [integrated evaluation](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/README.md) compared three finalists on matched patient folds. Histogram gradient boosting led with **0.2310 AP**, followed by Random Forest (0.2249) and logistic regression (0.2199). [PR #8](https://github.com/skadjei/CSCD613-Mini-Capstone/pull/8) awaits independent verification by yoselorm.

| Run in order | Prepare | Train | Evaluate |
|---|---|---|---|
| GitHub | [Stage 2](D3_Stage2.ipynb) | [Stage 3](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage3_Model_Training.ipynb) | [Stage 4](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage4_Evaluation.ipynb) |
| Colab | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D3/D3_Stage2.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage4_Evaluation.ipynb) |

Use the setup instructions below for data, local modules and saved files. Colab opens the notebook only.

For eligible hospital encounters involving people with diabetes, predict whether a readmission is recorded within 30 days. The positive class is uncommon, so missed returns and false alarms both matter.

## Stage 2 · Reproduce the cohort

[UCI Diabetes 130-US Hospitals, 1999–2008](https://doi.org/10.24432/C5230J) · CC BY 4.0 · [Results guide and charts](results/README.md)

Run the notebook from the top in Colab. The setup cell installs the modelling packages and mounts Drive under `MyDrive/CSCD613/D3_Stage2`. For Jupyter, start in D3 and run the following in a fresh environment.

```bash
python -m pip install jupyterlab numpy pandas scipy matplotlib psutil scikit-learn==1.7.2 imbalanced-learn==0.14.2
python -m jupyter lab D3_Stage2.ipynb
```

The notebook downloads the UCI archive automatically. Local runs write to `D3_Hospital_Readmission/`. Keep the data directory private. The shared [results](results/) combine the aggregate CSVs and figures.

- Start with 101,766 encounters. Excluding 1,652 deaths and 771 hospice discharges leaves 99,343 eligible encounters. Of these, 11,314 (11.39%) have a recorded return within 30 days.
- Map `<30` to 1 and `>30` or `NO` to 0. Preserve “not tested” for laboratory tests, treat question marks as missing and keep age bands ordered.
- Group by patient before splitting. Hold out 19,599 encounters with seed 41. Use stratified grouped five-fold validation twice on the other 79,744 encounters, with seeds 42 and 43. Exclude encounter and patient identifiers from predictors.
- Mutual information and Random Forest each select 15 predictors per fold. Both retained 14 in every fold. Use that overlap to discuss stability, then refit the selectors for each new training split.

See [balance counts](results/balance.csv), [selection stability](results/stability.csv) and [timings](results/timings.csv).

## Stage 3 · Model training and tuning

[Executed Stage 3 notebook](D3_Stage3_Model_Training.ipynb) · [Open Stage 3 in Colab](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D3/D3_Stage3_Model_Training.ipynb) · [Summary](results/stage3/summary.csv) · [Fold scores](results/stage3/fold_scores.csv)

Run the notebook in order using the Stage 2 environment. Use a separate private working folder for each person. The notebook reads the original UCI file or downloads it, rebuilds the Stage 2 cohort and checks saved splits if present. The recorded run used Python 3.12.16, NumPy 2.6.0, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.7.2, imbalanced-learn 0.14.2 and threadpoolctl 3.8.0. The first cell includes installation guidance.

1. Compare logistic regression, Gaussian Naive Bayes, decision tree, Random Forest and gradient boosting on all usable inputs, 15 MI inputs and 15 forest-selected inputs, with original training data and [SMOTENC](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html). This produces 30 configurations per split. SMOTENC preserves categorical levels while synthesising minority examples. It is used instead of MAHAKIL for these mixed inputs. Random undersampling remains a Stage 2 diagnostic.
2. For each of ten outer folds, test two settings per learner in two patient-grouped inner folds. Select by average precision and choose the F1 threshold using the selected setting’s inner predictions. Fit transformations and selectors on training rows only. Apply training-only sampling before one-hot encoding and feature masking.
3. Refit each configuration on its full outer training split. Record performance and elapsed times on the original validation encounters. The compact search produced 1,200 inner fits and 300 outer refits, excluding selector forests. The 19,599 held-out encounters have no Stage 3 predictions.
4. Keep **stage3_private/** and **data/** outside Git. The notebook resumes from local fold archives. Change the cache tag after changing code or split logic. To regenerate the saved predictions on another machine, rerun all cells. Only copy CSVs from **stage3_aggregate/** into [results/stage3](results/stage3/).

### Reading the results

| Output | Purpose |
|---|---|
| configurations.csv and search_space.csv | 30 configurations and the ten parameter settings |
| inner_search.csv | Both inner AP scores and their mean per candidate |
| fold_scores.csv | Outer metrics, parameters, thresholds, timings and confusion counts |
| selection_by_fold.csv and selection_frequency.csv | Selected input names and selection stability |
| summary.csv and fold_runtime.csv | Means, sample standard deviations and wall time per fold |

The highest preliminary mean average precision was **0.2221** (SD 0.0100) for **Forest / MI / Original**. AP is the tuning criterion. PR_AUC is separately calculated by trapezoidal integration. The integrated Stage 4 review below compares the finalists.

For ROC and PR curves, use the local fold archive’s actual outcomes and the array named by the configuration column (config). Match by fold number. Fold-level rows are paired across configurations. Repeated encounters and overlapping training sets limit independence. Never treat repeated predictions as independent observations.

### Independent replication

[Replication notebook](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage3_Replication.ipynb) · [Replication results](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage3_replication/README.md)

A second, independent run of the same 30 configurations used a local environment (Python 3.15, scikit-learn 1.10.0, imbalanced-learn 0.14.2). It tested three settings per learner on one grouped inner split and used an MCC threshold. scikit-learn 1.10 assigns patients to splits differently, so this run's holdout has 19,870 encounters instead of 19,599. Its findings agree with the team run: mean AP near 0.22 for the leaders, SMOTENC lowers performance for every learner, and Random Forest, gradient boosting and logistic regression lead. Its top configuration was gradient boosting on all predictors (AP 0.228 ± 0.009).

## Stage 4 · Integrated evaluation under review

[Executed evaluation notebook](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage4_Evaluation.ipynb) · [Review findings and figures](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/README.md) · [Finalists](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/finalists.csv) · [Locked model settings](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/run_info.json)

The reserved split contained 19,599 encounters. The selected threshold caught 909 early returns and missed 1,264, with 3,357 false alerts. Recall was 41.8% and precision was 21.3%. Review these trade-offs before using the results in the report.

1. Run Stage 2 then the team Stage 3 notebook above. Keep all ten private checkpoints. Restart with the same package versions to run Stage 4. Colab reads the team folder under `MyDrive/CSCD613/D3_Stage3_Model_Training`. Local Jupyter reads `D3_Hospital_Readmission`.
2. Run the integrated evaluation from top to bottom. The notebook verifies the 19,599-encounter holdout and ten validation folds, rechecks the 300 original results and applies the replication's evaluation procedures to those matched folds. Aggregate results go to `stage4_review/` under the training folder. Publish only the aggregate outputs in [results/stage4/](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/).
3. The focused experiment compares Logistic Regression, Random Forest and Gradient Boosting on 15 mutual-information predictors with original rows. Each family gets two candidates, one from each submission. Inner split seeds are 201–210 and 299 for the final refit. The main threshold maximises inner F1. MCC thresholds are reported separately. AP ranks models. Trapezoidal PR-AUC is a distinct measure.
4. Keep the [historical Stage 4 notebook](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage4_Replication.ipynb) and [replication evaluation](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4_replication/README.md) separate. The replication labels average precision as PR-AUC and uses different patients. Do not pool those scores or use its holdout to retune the review model.

Keep patient identifiers, individual predictions and private archives off GitHub. OpenAI Codex assisted with Stage 3, Stage 4 integration, checks and documentation. Record the assistance in the appendix.
