# D2 · Spending band preprocessing

[Run instructions](../README.md) · [Stage 2 notebook](../D2_Medical_Expenditure_Preprocessing.ipynb) · [Figures](figures/)

Use [fold cut points](bin_edges_by_fold.csv), [class counts](class_distribution.csv) and [excluded predictors](excluded_leakage_columns.csv) to audit the split. The [selection frequencies](selection_frequency.csv) describe stability. Refit preprocessing and selection within training folds when reproducing the comparisons.

The [Stage 3 scores](../results/stage3/fold_results.csv) cover 20 classification configurations and two continuous benchmarks. For the final interpretation use the [Stage 4 cut points and counts](../results/stage4/cut_points_and_class_counts.csv) and [test scores](../results/stage4/final_test_scores.csv). The Low band includes small positive expenditures.
