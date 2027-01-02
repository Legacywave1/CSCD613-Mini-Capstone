# Cross-dataset comparative analysis

[Report, page 2](../review/CSCD613_Review.pdf#page=2) · [Paired contrasts](paired.csv) · [Fold summaries](scores.csv)

![Five within-study comparisons](comparison.png)

Compare each row separately. D1 measures error in kg/ha, D3 measures average precision and the other studies use macro-F1. The values are on different scales. The CSV gives left minus right and applies Holm adjustment across 11 exploratory Wilcoxon tests. Fold overlap limits independence.

D4 gained 0.0531 macro-F1 with training-only SMOTE. In D3, SMOTENC reduced the Stage 3 mutual-information Random Forest AP by 0.0490. D5 undersampling changed macro-F1 by only −0.0003. Evaluate balancing for each learner and task. Run chart.py alongside paired.csv with pandas and matplotlib to recreate the figure.
