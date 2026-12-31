# D3 · Stage 3 training results

Use the [training notebook](../../D3_Stage3_Model_Training.ipynb) to reproduce these aggregate tables. The study compares five classifiers, three feature sets and two training distributions on identical patient-grouped folds.

| Question | Files |
|---|---|
| What was compared? | configurations.csv and search_space.csv |
| How were settings chosen? | inner_search.csv contains both inner average precision scores for every candidate. |
| How did each configuration perform? | fold_scores.csv contains outer validation metrics, timings, settings, thresholds and confusion counts. |
| Which features were retained? | selection_by_fold.csv and selection_frequency.csv |
| How do results vary? | summary.csv contains means and sample standard deviations. fold_runtime.csv includes preparation, tuning and evaluation. |

Average precision (AP) is the primary tuning criterion. PR_AUC is trapezoidal area under the precision–recall curve. Both use continuous scores. Thresholds for binary decisions come from inner predictions only. Match results by fold when comparing methods. Timings depend on hardware and concurrent work.

Keep validation predictions, split indices and encounter data private. Stage 4 uses those local predictions for curves and the aggregate tables for paired comparisons.
