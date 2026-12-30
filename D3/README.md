# D3 · Predicting readmission within 30 days

[Project overview](../README.md) · [Task checklist](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961799) · [Stage 2 notebook](D3_Stage2.ipynb) · [Open in Colab](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D3/D3_Stage2.ipynb)

**Assigned to skadjei and yoselorm** · Stages 3 and 4 due 31 December 2026 at 8:00 pm GMT

For eligible hospital encounters involving people with diabetes, predict whether a readmission is recorded within 30 days. The positive class is uncommon, so missed returns and false alarms both matter.

## Stage 2 · Reproduce the cohort

[UCI Diabetes 130-US Hospitals, 1999–2008](https://doi.org/10.24432/C5230J) · CC BY 4.0 · [Results guide and charts](results/README.md)

Run the notebook from the top in Colab. The setup cell installs the modelling packages and mounts Drive under `MyDrive/CSCD613/D3_Stage2`. For Jupyter, start in D3 and run the following in a fresh environment.

```bash
python -m pip install jupyterlab numpy pandas scipy matplotlib psutil scikit-learn==1.7.2 imbalanced-learn==0.14.2
python -m jupyter lab D3_Stage2.ipynb
```

The notebook downloads the UCI archive automatically. Local runs write to `D3_Hospital_Readmission/`. Keep the data directory private. The shared [results](results/) combine the aggregate CSVs and figures.

- Start with 101,766 encounters. Excluding 1,652 deaths and 771 hospice discharges leaves 99,343 eligible encounters. Of these, 11,314 (11.39%) have a recorded return within 30 days.
- Map `<30` to 1 and `>30` or `NO` to 0. Preserve “not tested” for laboratory tests, treat question marks as missing and keep age bands ordered.
- Group by patient before splitting. Hold out 19,599 encounters with seed 41. Use stratified grouped five-fold validation twice on the other 79,744 encounters, with seeds 42 and 43. Exclude encounter and patient identifiers from predictors.
- Mutual information and Random Forest each select 15 predictors per fold. Both retained 14 in every fold. Use that overlap to discuss stability, then refit the selectors for each new training split.

See [balance counts](results/balance.csv), [selection stability](results/stability.csv) and [timings](results/timings.csv).

## Stage 3 · Training plan

Compare logistic regression, Gaussian Naive Bayes, decision tree, Random Forest and gradient boosting. For each, compare original training data with SMOTENC applied to mixed features before final one-hot encoding. Explain why this SMOTE variant suits the data and cite it. MAHAKIL is the recommended course method. Check synthetic categories and leave validation patients unchanged. Five models × two feature sets × two balance conditions gives 20 configurations. Comparing all, MI and forest sets separately gives 30. Optional undersampling adds another 15.

Use matching outer folds and comparable tuning budgets. Fit preprocessing, selection and any resampling within training splits. Tune with inner validation, then score each outer validation fold once. Record seeds, search spaces, chosen settings, selected inputs, fit time and inference time.

## Stage 4 · Evaluation plan

Report MCC, ROC-AUC, PR-AUC, F1, G-mean, balanced accuracy, precision and recall. Include confusion matrices, ROC and precision–recall curves. Compare missed readmissions and false alerts at a training-chosen threshold. Explain what balancing changes and interpret feature importance as associations.

Report mean ± standard deviation and box or violin plots for fold scores. Rank the learners on a prespecified metric. Use Friedman with Nemenyi and a critical difference diagram, or Scott-Knott ESD. Use paired Wilcoxon tests for matched variants. Report effect sizes, p-values, Holm corrections where needed and limitations of dependent folds.

Choose one model using predictive quality, stability, statistical evidence, cost and interpretability. Include a feature explanation plot and a short recommendation for the report.

## Planned submissions

| Stage | Notebook | Evidence to save |
|---|---|---|
| 3 | `D3_Stage3_Model_Training.ipynb` | `results/stage3/` with configuration, tuning and fold tables |
| 4 | `D3_Stage4_Evaluation.ipynb` | `results/stage4/` with metrics, tests, figures and recommendation |

Keep individual predictions and split identifiers local. Record versions and run order. Link both commits on the task card, then move it to **Under Review** after a clean rerun.
