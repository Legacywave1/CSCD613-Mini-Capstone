# D3 · Predicting readmission within 30 days

[Project overview](../README.md) · [Task checklist](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961799) · [Stage 2 notebook](D3_Stage2.ipynb) · [Open in Colab](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D3/D3_Stage2.ipynb)

**Assigned to skadjei and yoselorm** · Stages 3 and 4 due 31 December 2026 at 8:00 pm GMT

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

The highest preliminary mean average precision was **0.2221** (SD 0.0100) for **Forest / MI / Original**. AP is the tuning criterion. PR_AUC is separately calculated by trapezoidal integration. The final choice requires Stage 4 statistical testing and interpretation.

For ROC and PR curves, use the local fold archive’s actual outcomes and the array named by the configuration column (config). Match by fold number. Fold-level rows are paired across configurations. Repeated encounters and overlapping training sets limit independence. Never treat repeated predictions as independent observations.

### Independent replication

[Replication notebook](D3_Stage3_Replication.ipynb) · [Replication results](results/stage3_replication/README.md)

A second, independent run of the same 30 configurations used a local environment (Python 3.15, scikit-learn 1.10.0, imbalanced-learn 0.14.2). It tested three settings per learner on one grouped inner split and used an MCC threshold. scikit-learn 1.10 assigns patients to splits differently, so this run's holdout has 19,870 encounters instead of 19,599. Its findings agree with the team run: mean PR-AUC about 0.22, SMOTENC lowers performance for every learner, and Random Forest, gradient boosting and logistic regression lead. Its top configuration was gradient boosting on all predictors (PR-AUC 0.228 ± 0.009).

## Stage 4 · Evaluation

[Evaluation notebook](D3_Stage4_Evaluation.ipynb) · [Results and figures](results/stage4/README.md)

Stage 4 evaluates the replication run, because it needs that run's private validation predictions for curves and holdout refitting. Run Stage 2, the replication notebook and Stage 4 in one environment. The notebook reports MCC, ROC-AUC, PR-AUC, F1, G-mean, balanced accuracy, precision and recall as mean ± SD, with confusion matrices, ROC and precision–recall curves, Friedman and Nemenyi tests with a critical difference diagram, paired Wilcoxon tests with Holm correction and rank-biserial effect sizes, a single holdout evaluation and permutation importance.

- **Learners.** Friedman χ² = 35.7, p < 0.001. Average PR-AUC ranks: gradient boosting 1.3, Random Forest 1.8, logistic regression 2.9, decision tree 4.3, Naive Bayes 4.7. With a Nemenyi critical difference of 1.93, gradient boosting and Random Forest beat the decision tree and Naive Bayes. The top three are statistically tied.
- **Balancing.** SMOTENC lowered PR-AUC and MCC in all 15 matched comparisons (Holm-adjusted p = 0.029, r = −1).
- **Feature selection.** On original rows, the 15-predictor subsets did not differ significantly from all predictors.
- **Recommendation.** Gradient boosting on all predictors with original rows. Holdout PR-AUC 0.243 (95% CI 0.224–0.265) and ROC-AUC 0.671 against a no-skill PR-AUC of 0.114. At the training-chosen threshold it caught 446 of 2,263 early readmissions with 933 false alerts. Previous inpatient visits and discharge disposition were the strongest associations.

Because the team run and the replication were statistically close at the top, either Random Forest or gradient boosting is a defensible final choice. Report the tie and the limitations of dependent folds.

## Deliverables

| Stage | Notebook | Evidence to save |
|---|---|---|
| 3 · team run | [D3_Stage3_Model_Training.ipynb](D3_Stage3_Model_Training.ipynb) | [results/stage3/](results/stage3/) with configuration, tuning and fold tables |
| 3 · replication | [D3_Stage3_Replication.ipynb](D3_Stage3_Replication.ipynb) | [results/stage3_replication/](results/stage3_replication/) with configuration, tuning, fold scores and timings |
| 4 · completed | [D3_Stage4_Evaluation.ipynb](D3_Stage4_Evaluation.ipynb) | [results/stage4/](results/stage4/) with metrics, tests, figures, holdout and recommendation |

Keep individual predictions and split identifiers local. Record versions and run order. Link both commits on the task card, then move it to **Under Review** after a clean rerun.

OpenAI Codex assisted with Stage 3 implementation, validation and documentation. Record the assistance in the project appendix.
