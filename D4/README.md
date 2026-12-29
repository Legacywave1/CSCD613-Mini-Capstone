# D4 — Winnipeg crop mapping

- **Owner** @smorttey (Member 4)
- **Reviewer** Member 5
- **Stage 2** Ready for a reviewer to rerun [D4_Stage2.ipynb](D4_Stage2.ipynb).

## Source and target

[Crop mapping using fused optical-radar data set](https://archive.ics.uci.edu/dataset/525/crop), UCI Machine Learning Repository (2020), [DOI 10.24432/C5G89D](https://doi.org/10.24432/C5G89D), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The target `label` identifies Corn, Peas, Canola, Soybeans, Oats, Wheat or Broadleaf. The source has 325,834 rows, 98 radar features and 76 optical features. Cleaning sets aside both rows in 32 pairs with identical predictors and conflicting crop labels. All 174 predictors remain available for the 325,770 cleaned observations.

## Run in Colab or Jupyter

1. Download the notebook from the branch under review and upload it to [Colab](https://colab.research.google.com/), or open it in Jupyter with `D4/` as the working directory. Allow roughly 2 GB of free disk space and at least 4 GB of RAM for a local run.
2. Use a fresh Python kernel. The recorded run used Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.7.2, Matplotlib 3.10.7 and psutil 7.1.3. The first code cell includes an optional installation command. Restart the kernel after installing packages.
3. Run all cells from the top. The notebook downloads and verifies the UCI ZIP. For offline use, place the [original ZIP](https://archive.ics.uci.edu/static/public/525/crop+mapping+using+fused+optical+radar+data+set.zip) in the working directory without renaming it.
4. The first six code cells recreate `d4_stage2/crop_clean_174.npz` with unscaled predictors, labels and zero-based source row IDs. Use this file for subsequent modelling. Keep `crop_ready.npz` as the earlier 20-feature reference only.
5. Check sections 9–12 against the two aggregate reports below. Each run writes local files under `d4_stage2/`. Keep row-level files, split indices and downloaded data out of Git.

## Stage 2 checks

The original split reserved 65,154 rows. Earlier holdout scores are preliminary because they were already used to compare weighting methods. Stage 2 uses the other 260,616 rows for five stratified folds repeated twice with seed 42.

Each fold fits its own scaler, correlations, ANOVA and weighted Random Forest rankings on the training portion. The selector retains 20 predictors, skipping a candidate when its absolute correlation with a retained feature reaches 0.95. The three diagnostic fits use the same selected features and validation rows. SMOTE creates synthetic observations only in the training portion.

- [Feature stability](results/D4_Feature_Stability.csv) lists all 174 predictors. Ten appeared in all ten splits. The selection counts sum to 200.
- [Imbalance comparison](results/D4_Imbalance_Comparison.csv) gives means and sample standard deviations as proportions. The table shows the means as percentages.

| Final forest fit | Macro F1 | Balanced accuracy | Peas recall | Broadleaf recall |
|---|---:|---:|---:|---:|
| Unweighted | 98.38% | 98.41% | 99.17% | 95.00% |
| Class weighting | 98.30% | 98.46% | 99.22% | 95.05% |
| Multiclass SMOTE | 97.75% | 99.06% | 99.72% | 99.07% |

SMOTE gave the highest recall for both rare crops. The unweighted fit gave the highest macro F1. No field IDs or coordinates are available, so neighbouring pixels may occur in both training and validation sets. These results may overestimate performance on unseen farms.

## Progress

- [x] Confirm dataset and target
- [x] Audit cleaning and leakage, document imbalance where relevant
- [x] Compare feature selection methods and report stability
- [ ] Tune five models and compare all versus selected features
- [ ] Report required metrics, statistical comparisons and model explanation
- [ ] Supply report section and slides
- [ ] Reviewer reran the notebook and checked outputs
