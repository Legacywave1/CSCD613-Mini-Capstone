# D3 · Integrated evaluation for review

**Gradient Boosting** leads on mean validation average precision (AP) among the three finalists. The gap to second place is 0.0060. This is a candidate for the capstone, not evidence of clinical utility or a global optimum.

## Same patients and same tuning budget

Both submissions contribute a candidate setting per model family. All three use the original training distribution and 15 predictors selected by mutual information inside each training fold. Two grouped inner folds determine the setting by AP and the cutoff by pooled F1. In the table each row reports ten outer folds. Times are mean classifier seconds per fold excluding preparation and tuning. Higher predictive scores and lower times are preferable.

| Family | AP ± SD | PR-AUC | ROC-AUC | MCC | F1 | Recall | Precision | Fit / predict (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.2310 ± 0.0106 | 0.2305 | 0.6727 | 0.1715 | 0.2863 | 45.7% | 21.0% | 23.334 / 0.482 |
| Random Forest | 0.2249 ± 0.0106 | 0.2245 | 0.6721 | 0.1720 | 0.2867 | 45.4% | 21.1% | 2.675 / 0.083 |
| Logistic Regression | 0.2199 ± 0.0096 | 0.2193 | 0.6664 | 0.1648 | 0.2808 | 42.4% | 21.1% | 0.145 / 0.000 |

The F1 rule aims to balance detection and precision. Maximising MCC instead gave 41.0% recall and 22.0% precision for the leading family on the same folds. The cutoff was fixed before test scoring. Logistic regression is simpler to inspect. Compare the small AP differences against fold variability, time and alert workload before preferring a more complex model.

## Reserved encounters

At cutoff 0.1439, Gradient Boosting detected 909 of 2,173 early readmissions, missed 1,264 and produced 3,357 false alerts. Recall was 41.8% and precision was 21.3%. Predicting no readmissions would achieve 88.9% accuracy but miss every early return. Holdout AP was 0.2281, versus a positive rate of 11.1%. See [patient bootstrap intervals](holdout.csv) and [final settings](run_info.json).

The largest average drops in AP after shuffling individual inputs were for number_inpatient, discharge_disposition_id, diag_1. These associations may reflect illness burden and patterns of care. They cannot show that a change in care would prevent a return. This historical US cohort needs independent validation and subgroup checks. This internal split may overlap the earlier replication's patient samples.

Histogram Gradient Boosting won all ten matched AP comparisons against Random Forest (Holm-adjusted p = 0.0059). Its average gain of 0.0060 cost about 8.7 times as much fitting time. Random Forest achieved nearly identical recall and marginally higher MCC. Use it as the faster alternative. Keep Logistic Regression as the interpretable baseline. The final boosting model used 200 iterations, 15 maximum leaves, learning rate 0.05 and no early stopping.

Prior inpatient visits may capture recurring hospital use. Discharge destination may reflect ongoing care needs, and primary diagnosis identifies broad differences in case mix. These factors warrant error analysis before any real use.

## Statistical evidence

- On all original predictors without resampling, the five Stage 3 learners differed overall (Friedman chi-square 30.16, p = 0.00000454, Kendall W = 0.754). The Nemenyi critical difference of 1.929 did not separate the three leading families. This comparison uses the original boosting implementation. See [ranks](nemenyi.csv) and [diagram](critical_difference.png).
- [Paired tests](wilcoxon.csv) use matched folds, rank-biserial effects and Holm adjustment within each metric and contrast family. SMOTENC reduced mean AP in all 15 comparisons. On original rows neither selector yielded a significant AP change after adjustment. This supports testing fewer inputs without claiming equivalence.
- [Finalist AP contrasts](finalist_pairs.csv) are a separate three-pair family. Folds share training patients across runs. Treat p-values as exploratory, especially after Stage 3 informed the shortlist.

## Evidence files

[Five-learner metrics](metrics_summary.csv) · [box plots](learner_boxplots.png) · [confusion matrices](confusion_matrices.png) · [five ROC and PR curves](team_roc_pr_curves.png) · [finalist curves](roc_pr_curves.png) · [holdout matrix](holdout_matrix.png) · [permutation plot](permutation_importance.png)

Curves and development confusion counts use folds 1–5 so each encounter contributes once per learner. AP uses the step definition. PR-AUC uses trapezoidal integration. [Finalist means and SDs](finalists.csv) include both threshold rules on the same predictions. [Candidate settings](candidate_settings.json) follow list order 0 and 1 in the [inner search](finalist_tuning.csv) and [fold results](finalist_folds.csv).
