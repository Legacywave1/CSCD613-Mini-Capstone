# D3 · Stage 2 results

[Hospital readmission notebook](../D3_Stage2.ipynb) · [UCI Diabetes 130-US Hospitals](https://doi.org/10.24432/C5230J)

Of 101,766 encounters, 99,343 remained after excluding 1,652 deaths and 771 hospice discharges. Early readmission occurred in 11,314 eligible encounters (11.39%). The unit is an encounter, and all visits for one patient stay in the same split.

## How to read the results

| Files | What to check |
|---|---|
| cohort.csv and audit.csv | Eligibility, target counts, feature types, missingness and unique values |
| summary.csv and outliers.csv | Numeric summaries and outlier checks in the development set |
| balance.csv | Original, undersampled and SMOTENC training counts alongside unchanged validation counts |
| rankings.csv and stability.csv | Mutual information and Random Forest scores by fold and selection frequencies |
| timings.csv | Fold runtime in seconds and end-of-fold memory in MiB, which can be lower than peak memory |

Each selector retained 15 features per fold. Both selected **14 features in all ten folds**. Refit selection inside each Stage 3 training split. The shared features describe stability and do not define a fixed model input list. Predictive performance remains to be evaluated.

## Figures

![Training balance and feature selection frequency](balance_stability.png)
![Development distributions](distributions.png)
![Readmission rates and missingness](rates_missing.png)
![Outliers and correlations](outliers_correlations.png)

## Reproduce

Run the linked notebook from the first cell. The grouped holdout uses seed 41 (19,599 encounters). The remaining 79,744 encounters use five grouped folds repeated with seeds 42 and 43. This run used pandas 3.1.2, scikit-learn 1.7.2 and imbalanced-learn 0.14.2. The notebook saves CSVs in results and PNGs in figures. This folder combines those aggregate files. Keep the data folder, row-level exports and split indices private.

## Follow the same patients through evaluation

[Stage 3](stage3/README.md) evaluates five learners using the same patient partitions. The [integrated Stage 4 analysis](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/README.md) in PR #8 uses the 19,599-encounter holdout. Keep the independent replication with its different split separate. See [D3](../README.md) for the verification steps.
