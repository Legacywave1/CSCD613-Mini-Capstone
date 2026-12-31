# D5 | Classifying six chronic conditions

## Recommendation

Use **histogram gradient boosting with 12 predictors and the original label frequencies** for this survey task. It had the highest mean macro-F1 across ten matched validation folds, **0.5006 ± 0.0016**. The gap to the next configuration (histogram gradient boosting, all predictors, undersampled) was 0.00030. A difference under 0.002 is small by our prespecified convention.

For the same inputs and sampling policy, the five learners had Friedman χ² = 39.28, Kendall’s W = 0.982 and Holm-adjusted permutation p = 0.00008. Compared with random forest, the mean rank gap was 1.10 against a critical difference of 1.93 (Nemenyi p = 0.5261). The difference from the next learner was inconclusive. Repeated respondents and overlapping training sets make all tests exploratory.

| Change for Boosting | Fixed factor | Mean Δ macro-F1 | Rank-biserial r | Raw p | Holm p |
|---|---|---:|---:|---:|---:|
| selected - all | original | -0.00557 | -1.000 | 0.0020 | 0.0391 |
| undersampled - original | all | -0.00030 | -0.345 | 0.3750 | 1.0000 |

The recommended model took 11.67 seconds to refit on 96,000 rows and 0.694 seconds to score 24,000 rows on average. Logistic regression scored 0.4966 and took 3.86 and 0.076 seconds respectively. Its coefficients are easier to inspect. The extra computation buys a small increase in macro-F1. The eight-question subset was identical across the ten folds, yet removing four questions lowered the score. Keeping the original label frequencies also retains every training case. Binary Relevance needs six fits per setting and ignores direct dependence between outcomes. For larger samples, share preprocessing within a fold and limit parallel workers to available memory.

## Validation errors

Of 150,000 respondents, 71,739 had at least two positive labels and 35,814 had none. All 64 combinations appeared. Cardinality was 1.591 and density 0.265. A single wrong label prevents an exact match. The model got all six right for 14.88% of respondents, with errors on 30.17% of individual labels. Exact match was 27.27% with no positives and 12.09% with at least two. In the full sample, 37,523 respondents had both hypertension and high cholesterol. For validation cases with this pair, exact match averaged 19.72%.

Micro-F1 (0.5748) gives common labels more influence. Macro-F1 weights each condition equally. Kidney disease prevalence was 4.69%. Its mean precision was 17.12% and recall was 38.10%, leaving about 698 missed positives and 2,086 false positives per validation fold. Maximising each label’s F1 can favour low thresholds and many false positives, especially for rare conditions.

| Condition | Validation precision | Recall | F1 | Final threshold |
|---|---:|---:|---:|---:|
| Diabetes | 0.317 | 0.623 | 0.420 | 0.20 |
| Hypertension | 0.573 | 0.843 | 0.682 | 0.35 |
| Kidney disease | 0.171 | 0.381 | 0.236 | 0.11 |
| Depression | 0.376 | 0.592 | 0.460 | 0.22 |
| High cholesterol | 0.512 | 0.863 | 0.643 | 0.31 |
| Obesity | 0.440 | 0.782 | 0.563 | 0.28 |

The final development fit used max_leaf_nodes = 15, learning_rate = 0.08, 45 iterations, at least 40 observations per leaf and no early stopping. [Full settings](selection.json) include fixed parameters and six seeds. Thresholds come from two-fold out-of-fold development scores. They are decision cutoffs for this experiment and have no clinical interpretation.

## Separate holdout evaluation

On 30,000 reserved respondents the locked model achieved **macro-F1 0.5035**, micro-F1 0.5760, exact match 14.23%, Hamming loss 0.3035, Jaccard 0.4112, ranking loss 0.1424 and coverage 2.349 labels. It identified 544 of 1,408 kidney disease positives and produced 2,580 false positives. The Stage 2 rerun reproduced the seeded split used here. The earlier Colab position file was unavailable for an independent check.

## Interpretation and limits

Shuffling **age at interview, capped at 80** reduced validation macro-F1 by 0.0612. Shuffling **overall self-rated health** reduced it by 0.0585. Age captures differences in time available to develop or receive a diagnosis. A person’s overall health rating may already reflect their diagnoses. Correlation can redistribute [permutation importance](permutation_importance.png) across questions.

Excluding 198,121 respondents with unknown outcomes raised observed hypertension prevalence by 3.12 percentage points relative to all known responses. The random sample represents the eligible records without survey weighting. Diagnosis depends partly on access to care. Obesity uses self-reported measurements. These US survey data describe recorded conditions at interview and cannot establish future onset, causation or performance in Ghana.
