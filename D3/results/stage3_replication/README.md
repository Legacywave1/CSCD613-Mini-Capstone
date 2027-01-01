> **Historical replication.** Here PR-AUC denotes average precision. These splits differ from the team run. Use the [integrated evaluation](../stage4/README.md) for the review decision.

# D3 · Stage 3 replication results

[Replication notebook](../../D3_Stage3_Replication.ipynb) · [Team Stage 3 results](../stage3/README.md) · [Stage 2 results](../README.md)

Five learners × three feature sets × two training distributions give 30 configurations. Each was tuned on a grouped inner split and then scored once on each of the ten outer validation folds from Stage 2, giving 300 fold scores and 900 tuning fits. Validation patients and the holdout were never resampled or used for tuning.

## Headline

| Configuration | PR-AUC | ROC-AUC | MCC | Recall | Precision | Fit (s) |
|---|---|---|---|---|---|---|
| GB · all predictors · original | **0.228 ± 0.009** | 0.674 ± 0.006 | 0.171 ± 0.009 | 0.365 ± 0.093 | 0.233 ± 0.022 | 16.4 |
| RF · RF top 15 · original | 0.227 ± 0.009 | 0.674 ± 0.005 | 0.167 ± 0.011 | 0.310 ± 0.095 | 0.250 ± 0.030 | 7.4 |
| GB · MI top 15 · original | 0.227 ± 0.009 | 0.673 ± 0.007 | 0.170 ± 0.009 | 0.395 ± 0.105 | 0.225 ± 0.024 | 7.0 |
| LR · RF top 15 · original | 0.215 ± 0.008 | 0.666 ± 0.006 | 0.159 ± 0.006 | 0.362 ± 0.127 | 0.227 ± 0.035 | 0.6 |
| DT · MI top 15 · original | 0.202 ± 0.008 | 0.648 ± 0.009 | 0.143 ± 0.020 | 0.299 ± 0.110 | 0.231 ± 0.038 | 0.5 |
| NB · MI top 15 · original | 0.199 ± 0.008 | 0.648 ± 0.007 | 0.141 ± 0.009 | 0.431 ± 0.078 | 0.191 ± 0.013 | 0.5 |

Mean ± standard deviation over ten outer folds. The no-skill PR-AUC equals the positive rate, 0.114. All 30 rows are in [summary.csv](summary.csv).

- **Boosting and forests lead.** Gradient boosting and Random Forest form the top group, ahead of logistic regression, then the decision tree and Naive Bayes.
- **SMOTENC lowered PR-AUC for every learner and feature set**, by 0.022 (GB, NB) to 0.053 (RF) on average. It raised recall for GB and RF at the chosen thresholds, at the cost of precision. Within each learner, every original-data configuration outranks every SMOTENC configuration.
- **Fifteen selected predictors matched all predictors.** Mean PR-AUC by feature set differs by less than 0.01 within each learner, and the subsets fit faster.
- Discrimination is modest (ROC-AUC about 0.67), in line with published work on this dataset.

## Files

| File | Contents |
|---|---|
| configurations.csv | The 30 configurations and each learner's three candidate settings |
| tuning.csv | Inner PR-AUC, fit and prediction time for every candidate in every fold (900 rows) |
| fold_scores.csv | Outer-fold metrics, confusion counts, threshold, chosen setting, input columns, training rows and timing (300 rows) |
| summary.csv | Mean and standard deviation per configuration |
| chosen_settings.csv | How often each candidate setting won tuning |
| selected_features.csv | The 15 MI and 15 RF predictors chosen in each outer fold |
| fold_scores.png | PR-AUC and MCC box plots for all configurations |
| run_info.json | Package versions, seeds and the tuning and threshold rules |

## Method notes

- **Tuning.** Three prespecified candidates per learner, compared on inner-validation PR-AUC. The inner split is the first fold of a grouped, stratified five-fold split of the outer training rows (seed 1000 + fold). Preprocessing, both selectors and SMOTENC are refitted on the inner training rows.
- **Threshold.** The cut-off that maximises MCC on the inner validation rows, applied unchanged to the outer fold.
- **Seeds.** Model and SMOTENC seed 100 + fold. Splits come from Stage 2 (holdout seed 41, repeats 42 and 43).
- **Limitation.** Several learners chose a setting at the edge of their grid (LR C = 0.01, NB smoothing 0.01, DT depth 14 with leaves of 200, GB learning rate 0.05 with 15 leaves). A wider search might improve them slightly. The equal three-candidate budget keeps the comparison fair.
- **Environment.** This run used Python 3.15, scikit-learn 1.10.0 and imbalanced-learn 0.14.2 on a 2020 Intel MacBook. scikit-learn 1.7.2 has no build for Python 3.15. Split assignment differs between these versions, so the local holdout has 19,870 encounters instead of the 19,599 recorded for Stage 2. Run Stage 2 and Stage 3 in the same environment so they share one set of splits. The ten folds took 116 minutes of computation (9–19 minutes each), excluding a pause while the laptop slept.

Validation probabilities are saved privately as `D3_Hospital_Readmission/stage3/validation_predictions.csv.gz` for Stage 4. They carry row positions and are not committed.
