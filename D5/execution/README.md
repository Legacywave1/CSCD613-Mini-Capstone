# D5 validation rerun | Stages 3 and 4

**The same configuration won both runs.** Boosting with all features and the original class distribution achieved a mean validation macro-F1 of 0.500588. All seven scores for that configuration matched on all ten folds within an absolute tolerance of 1e-10. This is a validation result. Use [the approved evaluation](../results/stage4/) for the original final test results.

## What changed

Across 20 configurations and ten folds, 69 of 200 rows differed on at least one metric beyond tolerance. Macro-F1 changed in 65 rows. The largest change in a configuration's mean macro-F1 was about 0.000293 (Tree, selected features, undersampled). The two all-feature Forest configurations exchanged third and fourth place. At least one decision threshold changed in 48 rows and the chosen tuning candidate changed in three. The precise cause is unresolved.

[Fold audit](fold_audit.csv) shows absolute differences for every fold and configuration. [Table comparison](rerun_comparison.csv) reports maximum differences and counts outside tolerance for each numeric field. Times are excluded. Stage 4 recomputes the same fold metrics from predictions, so those rows are counted once above.

## How to check

1. Use the [D5 instructions](../README.md) and a clean results directory in a separate working copy. The reference is main at b435fac. Use the BRFSS v0.2.2 source and the pinned dependencies. Keep the data and individual predictions private.
2. Run preprocessing, [training](D5_Stage3_Model_Training.ipynb) and [evaluation](D5_Stage4_Evaluation.ipynb) in order. These executed copies preserve the source cells. To run them from this folder, set D5_DIR to the absolute path of the parent D5 folder or use the original notebooks there.
3. This AI-assisted run used separate kernels, preinstalled packages, CPython 3.12.13 and three workers. The saved run recorded 3.12.16 and five workers. D5_FINAL_TEST was 0 to keep the holdout closed. The final test was not repeated.
4. Legacywave1 or andy111222 should independently rerun the validation, check the changed rows against [saved training](../results/stage3/) and the evaluation summary, and record their name, environment, findings and acceptance or remaining concerns on the D5 card before closure.
