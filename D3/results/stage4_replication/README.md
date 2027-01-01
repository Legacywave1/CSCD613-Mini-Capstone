> **Historical replication.** Here PR-AUC denotes average precision. These splits differ from the team run. Use the [integrated evaluation](../stage4/README.md) for the review decision.

# D3 · Stage 4 results

[Evaluation notebook](../../D3_Stage4_Replication.ipynb) · [Stage 3 replication results](../stage3_replication/README.md)

**Recommendation: histogram gradient boosting on all predictors, trained on the original rows (`GB-All-Original`).**

| | PR-AUC | ROC-AUC | MCC | Recall | Precision |
|---|---|---|---|---|---|
| Cross-validation (10 folds, mean ± SD) | 0.228 ± 0.009 | 0.674 ± 0.006 | 0.171 ± 0.009 | 0.365 ± 0.093 | 0.233 ± 0.022 |
| Holdout, used once (95% patient bootstrap CI) | **0.243** (0.224–0.265) | 0.671 (0.657–0.684) | 0.180 (0.158–0.204) | 0.197 (0.175–0.220) | 0.323 (0.296–0.351) |

No-skill PR-AUC is 0.114. On the holdout the model caught 446 of 2,263 early readmissions and raised 933 false alerts at a training-chosen threshold of 0.228.

## Findings

1. **Learners differ.** Friedman χ² = 35.7, p < 0.001, Kendall's W = 0.89. Average ranks: GB 1.3, RF 1.8, LR 2.9, DT 4.3, NB 4.7. With a Nemenyi critical difference of 1.93, GB and RF beat DT and NB, but GB, RF and LR are statistically tied.
2. **SMOTENC hurts.** It lowered PR-AUC and MCC in all 15 learner × feature-set pairs. Every paired Wilcoxon test was significant after Holm correction (adjusted p = 0.029, r = −1).
3. **Fifteen predictors are enough.** On original rows, neither selected subset differed significantly from all predictors (Holm-adjusted p ≥ 0.14). `GB-MI-Original` is a cheaper near-equivalent (0.227 ± 0.009 PR-AUC, half the fit time).
4. **Leading inputs.** Previous inpatient visits and discharge disposition dominate permutation importance, then payer code, primary diagnosis and medical specialty. These are associations.

## Files

| File | Contents |
|---|---|
| metrics_summary.csv | Eight metrics as mean ± SD for all 30 configurations |
| friedman.csv, nemenyi.csv, critical_difference.png | Learner comparison on PR-AUC using each learner's representative configuration |
| learner_boxplots.png | PR-AUC, ROC-AUC and MCC fold scores for those configurations |
| wilcoxon.csv | Paired tests, effect sizes and Holm-adjusted p-values for balancing and feature selection |
| alerts.csv, confusion_matrices.png | Caught, missed and false alerts summed over the ten folds |
| roc_pr_curves.png | ROC and precision–recall curves, folds 1–5 pooled |
| holdout.csv | Single holdout evaluation with bootstrap intervals and confusion counts |
| permutation_importance.csv, .png | Fall in holdout PR-AUC when each original variable is shuffled |
| run_info.json | Versions, chosen configuration, holdout setting and threshold |

Representative configurations were chosen per learner by mean *inner* PR-AUC, so the outer folds remain an unbiased comparison. The limitations are listed in the notebook's final section: dependent folds, a small tuning grid, fairness checks still needed for payer and race, and older US data.

![Critical difference diagram](critical_difference.png)
![ROC and precision–recall curves](roc_pr_curves.png)
![Confusion matrices](confusion_matrices.png)
![Permutation importance](permutation_importance.png)
