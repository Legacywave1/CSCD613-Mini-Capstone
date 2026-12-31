# D2 recommendation: medical expenditure bands (MEPS 2022)

**Recommended model:** Gradient boosting (HistGradientBoosting), log1p + K-means bands, all features.
Final hyperparameters: {"class_weight": null, "l2_regularization": 2.1516897298083326, "learning_rate": 0.03198325416074072, "max_leaf_nodes": 31, "min_samples_leaf": 183}. Bin edges learned on the training set: US$25 and US$2,474.

## Evidence
* Nested CV (10 outer folds): macro-F1 0.570 ± 0.012, balanced accuracy 0.557, QWK 0.517, MAE 0.415 bands. Highest mean macro-F1 of the 20 configurations.
* Friedman tests significant in all blocks; in its block it has the best average rank. Nemenyi: significantly better than k-NN, statistically tied with RF, MLP and LR.
* Hold-out test (used once, after selection): macro-F1 0.575, balanced accuracy 0.564, QWK 0.521, MAE 0.416; consistent with CV.
* Strongest predictors (permutation importance on the test set): INSCOV22, AGE22X, HIBPDX, RACETHX, DIABDX_M18.

## Trade-offs
* Logistic regression is statistically tied (macro-F1 0.562 with the same bands), faster and fully interpretable: the recommended alternative where transparency matters more than the last point of macro-F1.
* In-fold feature selection (about 16 of 20 variables) gave no significant change, so the simpler all-feature pipeline is kept.
* Class weighting: for the chosen model, balanced weights significantly lower macro-F1 by 0.010 but raise Low (non-user) recall from 0.39 to 0.66. Untreated training is kept for the primary metric; weights are the better option if missing non-users is costlier than missing high spenders.
* Predicting log spending and then binning was significantly worse than classifying directly.

## Limitations
* Modest accuracy: survey answers separate high spenders well, but many non-users look like light users (Low recall about 0.4).
* The 10 outer folds overlap (repeated CV), so p-values are somewhat optimistic; the tuning budget was modest but equal for all learners.
* MEPS survey weights were not used, so results describe the sample, not the US population; US costs and insurance differ from Ghana.
* Possible bias: self-reported conditions and health ratings; race/ethnicity and insurance act as proxies for access to care, so predictions can mirror existing inequalities and should not be used to ration care.
