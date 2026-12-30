# D5 · Classifying co-occurring chronic conditions

[Project overview](../README.md) · [Task checklist](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362962178) · [Stage 2 notebook](D5_Chronic_Disease_Preprocessing.ipynb) · [Open in Colab](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Chronic_Disease_Preprocessing.ipynb)

**Assigned to Legacywave1** · Stages 3 and 4 due 31 December 2026 at 8:00 pm GMT

Predict six recorded conditions per adult. One person may have several positive labels. The survey supports cross-sectional classification and cannot establish future onset or causality.

## Stage 2 · Reproduce the survey sample

Use the **BRFSS 2021 and 2023** component of V. Thieu’s [HCDD v0.2.2 release](https://doi.org/10.5281/zenodo.24987430), CC BY 4.0. The [Kaggle dataset](https://www.kaggle.com/datasets/vanthieu/harmonized-chronic-disease-data) includes the coding dictionary.

| Target field | Recorded condition |
|---|---|
| `diabetes_self` | Diabetes |
| `hypertension_self` | Hypertension |
| `ckd_self` | Kidney disease |
| `depression_self` | Depression |
| `dyslipidemia_self` | High cholesterol |
| `obesity_self` | Obesity derived from self-reported height and weight |

1. Open the notebook in Python 3.11 or 3.12. Run the installation cell in Section 2 for NumPy, pandas, scikit-learn, matplotlib, PyArrow, iterative-stratification, KaggleHub and joblib. Restart the kernel after installation if needed.
2. Leave `INPUT_FILE = None` for the automatic download or point it to the local `hcdd_brfss_v0.2.2.parquet` file. Use the BRFSS file to match the notebook schema.
3. Keep `QUICK_CHECK = False` for reportable runs. The default sample is 150,000 eligible rows without replacement, seed 42. Set `SAMPLE_N = None` to use all eligible rows. Record the actual run size and sampling decision.
4. Run through Section 14. Review the timestamped `D5_outputs/` directory and share only aggregate tables, figures and verified interpretations. Keep source row indices private.

Exclude rows with unknown target labels from the complete-label analysis and report the exclusions. Keep outcome fields and direct derivations such as BMI away from predictors. Describe label prevalence, co-occurrence, cardinality (average positives per row), density (cardinality divided by six) and distinct label combinations.

**Split decision before training.** The notebook reserves 20% with seed 42 and runs two iterative folds five times in full mode. The board proposes five folds twice. These produce different partitions. To reuse Stage 2, keep the notebook’s five repeats of two folds for every model and document this choice on the card. If changing designs, regenerate all folds and comparisons together.

## Stage 3 · Training plan

Wrap each of five base classifiers in Binary Relevance or document an alternative. Suggested learners are logistic regression, Bernoulli Naive Bayes with training-fitted binarisation, decision tree, Random Forest and gradient boosting. Compare all predictors with fold-selected subsets (10 configurations). For imbalanced labels compare original and balanced training and explain per-label handling. Tune decision thresholds within training data. Preserve the same six-label order for predicted decisions and scores.

Use matching outer folds and comparable tuning budgets. Fit preprocessing, selection and any resampling within training splits. Tune with inner validation, then score each outer validation fold once. Record seeds, search spaces, chosen settings, selected inputs, fit time and inference time.

## Stage 4 · Evaluation plan

Report Hamming loss, exact-match accuracy, micro-F1, macro-F1, Jaccard index and ranking loss or coverage error. Use continuous label scores for ranking. Show per-label errors, explain micro vs macro differences and discuss threshold choices, missing labels, sampling and scalability.

Report mean ± standard deviation and box or violin plots for fold scores. Rank the learners on a prespecified metric. Use Friedman with Nemenyi and a critical difference diagram, or Scott-Knott ESD. Use paired Wilcoxon tests for matched variants. Report effect sizes, p-values, Holm corrections where needed and limitations of dependent folds.

Choose one model using predictive quality, stability, statistical evidence, cost and interpretability. Include a feature explanation plot and a short recommendation for the report.

## Planned submissions

| Stage | Notebook | Evidence to save |
|---|---|---|
| 3 | `D5_Stage3_Model_Training.ipynb` | `results/stage3/` with configuration, tuning and fold tables |
| 4 | `D5_Stage4_Evaluation.ipynb` | `results/stage4/` with metrics, tests, figures and recommendation |

Keep individual predictions and split identifiers local. Record versions and run order. Link both commits on the task card, then move it to **Under Review** after a clean rerun.
