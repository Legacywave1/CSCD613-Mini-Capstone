# D5 · Classifying co-occurring chronic conditions

[Project overview](../README.md) · [Board card](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362962178) · [Evaluation evidence](results/stage4/recommendation.md)

**Corrections** · Legacywave1 and andy111222

Binary Relevance with histogram gradient boosting, all 12 predictors and original label frequencies achieved **0.5006 validation macro-F1** and 0.5035 on 30,000 reserved respondents. The six labels describe current survey responses. Confirm the [training](https://github.com/skadjei/CSCD613-Mini-Capstone/commit/73d576c) and [evaluation](https://github.com/skadjei/CSCD613-Mini-Capstone/commit/e7de919) evidence on the card, publish executed notebooks or HTML and record the peer check.

| Run in order | Prepare | Train | Evaluate |
|---|---|---|---|
| GitHub | [Stage 2](D5_Chronic_Disease_Preprocessing.ipynb) | [Stage 3](D5_Stage3_Model_Training.ipynb) | [Stage 4](D5_Stage4_Evaluation.ipynb) |
| Colab | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Chronic_Disease_Preprocessing.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Stage4_Evaluation.ipynb) |

Use the setup instructions below for data, local modules and saved files. Colab opens the notebook only.

An adult can have zero to six positive labels. The task is to classify the conditions recorded at interview. The data contain no follow-up period from which to infer future disease onset. Read the [recommendation](results/stage4/recommendation.md), [validation means and standard deviations](results/stage4/mean_sd.csv) and [separate test estimates](results/stage4/holdout_metrics.csv).

## Data access and label definitions

Use V. Thieu’s [Harmonized Chronic Disease Data v0.2.2](https://doi.org/10.5281/zenodo.24987430), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Kaggle distribution](https://www.kaggle.com/datasets/vanthieu/harmonized-chronic-disease-data/versions/1) includes a dictionary and guidance on coding. Use only the BRFSS 2021 and 2023 file, `hcdd_brfss_v0.2.2.parquet`. Put the unmodified file in `D5/data/`. Stage 3 checks its SHA-256 against [the recorded cohort](results/stage3/cohort.json). No survey records are distributed here.

The order in this table is fixed for the response matrix, six positive-class probabilities, thresholds and binary decisions. The original [CDC 2021](https://www.cdc.gov/brfss/annual_data/annual_2021.html) and [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html) questionnaires and HCDD harmonisation rules define the labels.

| HCDD field | Positive criterion and coding | BRFSS variable | Sample positive |
|---|---|---|---:|
| `diabetes_self` | Told of diabetes. Pregnancy-only, borderline and prediabetes responses count as negative. | DIABETE4 | 22,177 (14.78%) |
| `hypertension_self` | Told of high blood pressure. Pregnancy-only and borderline responses count as negative. | BPHIGH6 | 64,907 (43.27%) |
| `ckd_self` | Reported kidney disease, excluding stones, bladder infections and incontinence. | CHCKDNY2 | 7,042 (4.69%) |
| `depression_self` | Reported a depressive disorder diagnosis. | ADDEPEV3 | 30,389 (20.26%) |
| `dyslipidemia_self` | Told of high cholesterol, used as a proxy for dyslipidaemia. | TOLDHI3 | 62,335 (41.56%) |
| `obesity_self` | BMI ≥ 30 kg/m², calculated by the source using reported height and weight. | _BMI5 | 51,759 (34.51%) |

The harmonised binary fields are used directly. Blank, unknown or refused responses stay missing. A known zero remains a valid negative. Of 872,016 rows, zero were removed for duplicates or conflicting keys and zero values failed range checks. Across labels 4.23% of cells were missing. Requiring six known labels excluded 198,121 people, leaving 673,895 eligible. [Label audit](results/stage3/label_audit.csv) compares each label's available-case, complete-case, sample and development frequencies. The largest observed prevalence shift was +3.12 percentage points for hypertension.

Stage 2 sampled 150,000 eligible respondents uniformly without replacement with seed 42. This controls the cost of nested cross-validation while retaining 7,042 positive kidney disease examples. There were 1.591 positive labels per person, density 0.265 and 64 distinct sets. The 35,814 all-negative rows remain valid. At least two conditions occurred in 71,739 respondents. The most common pair, hypertension and high cholesterol, occurred in 37,523, including longer sets.

Predictors cover age, physical health days, sex, education, income, smoking, alcohol, physical activity, insurance, regular care, cost barriers and self-rated health. [Field definitions and stability](results/stage3/feature_stability.csv) identify the exact columns. Missing values accounted for 2.28% of predictor cells. The allowlist excludes identifiers, release, survey weights, outcomes, BMI and its inputs, treatment and diagnosis indicators and mental health symptom days. These unweighted results concern the analytic sample. Differences in access to care, recall, complete-case selection and self-reported measurements can affect performance.

## Setup and run order

Use a clean Python 3.12 environment. Tested with CPython 3.12.16. The [requirements](requirements.txt) pin the versions used for modelling and notebook execution, including scikit-learn 1.7.2, pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0 and iterative-stratification 0.1.9.

From the repository root, on a POSIX shell, run

```bash
cd D5
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export D5_WORKERS=2
jupyter lab
```

The local file route requires no credentials. Alternatively, install `kagglehub` to enable the notebooks’ optional automatic download. On Colab, use [the original Stage 2 notebook](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Chronic_Disease_Preprocessing.ipynb), then place the whole D5 folder including [d5_pipeline.py](d5_pipeline.py) in the same private runtime. Set `D5_DIR` if the folder is elsewhere. Keep the same private storage mounted between notebooks. A single downloaded notebook cannot import the shared module by itself.

1. **Stage 2** — Run the original notebook through Section 14. Leave `INPUT_FILE = None` if the file is in `data/`. Keep `QUICK_CHECK = False`, `SAMPLE_N = 150_000` and seed 42. The installation cell can be skipped when dependencies are already installed. Retain the private `D5_outputs/analysis_*/split_positions.npz`. The original notebook and its saved pilot outputs are unchanged.
2. **Stage 3** — Restart the kernel and run all cells in [D5_Stage3_Model_Training.ipynb](D5_Stage3_Model_Training.ipynb). It checks the latest Stage 2 analysis under this folder. For another location set `D5_STAGE2_SPLIT` to its private NPZ path and `HCDD_FILE` to the original parquet. Three ordered position checksums also protect against silent changes. Stop if the checks fail. Look for [verified.json](results/stage3/verified.json) with 200 verified results and no failed folds.
3. **Stage 4** — In a fresh kernel run [D5_Stage4_Evaluation.ipynb](D5_Stage4_Evaluation.ipynb) using the same private directory. It recomputes every metric from predictions, validates alignment, compares the learners, locks the choice and estimates permutation importance. Validation runs default to skipping the test. To reproduce the complete report on the locked analysis, set `%env D5_FINAL_TEST=1` in the Stage 4 kernel before running the notebook. The private receipt prevents a second evaluation for a different choice. A validation-only run leaves any existing test CSVs untouched and omits test values from the regenerated recommendation. To require an exact match to a previous validation choice, copy its `selection.json` outside `results/` and set `D5_SELECTION_LOCK` to the copy before running the locked assessment.
4. **Review** — Check [the experiment protocol](results/stage3/protocol.json), [the final settings](results/stage4/selection.json) and [the validation results](results/stage4/summary.csv). Have another team member reproduce the outputs before approval. Keep private files local throughout.

The private location defaults to `D5/.d5_private/`. To store it outside the checkout set `D5_PRIVATE` to an absolute directory before importing the module in both notebooks. It holds development data, split positions, individual predictions, thresholds and diagnostic logs. Do not upload it, the original data, `D5_outputs/`, notebook execution logs or credentials. Stage 3 regenerates private predictions for a reviewer, which Stage 4 requires.

## Experimental design

Stage 2 used two folds repeated five times for a pilot. Following the D5 task, Stage 3 keeps the same 30,000 reserved cases from the Stage 2 rerun and generates **five iterative folds repeated twice** on the remaining 120,000 people. Every learner and variant uses those ten identical splits. Each split trains on 96,000 and validates on 24,000. Pilot averages are excluded from comparisons. The historical Colab index file was unavailable. The development set matched the saved notebook's 28,667 all-negative cases, 57,453 multiple-positive cases and 117,619 observed physical health day counts. A second reconstruction with the Colab numerical and splitting library versions (NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, SciPy 1.16.3, PyArrow 23.0.1, iterative-stratification 0.1.9) matched all 23 position arrays exactly, including the 20 pilot fold arrays. This supports the reconstruction without independently verifying the historical file.

| Procedure | Seeds and choices |
|---|---|
| Sample and iterative 80/20 split | 42 for each procedure |
| Repeated stratification | 43 and 44 |
| Outer model fitting and two-fold inner split | 42 + 1,000 × split number, numbered 1 through 10 |
| Inner fitting | Outer seed + 100 × inner fold number, 1 or 2 |
| Per-label sampling and stochastic learners | Partition fit seed + label position, numbered 0 through 5 |
| Final development tuning and fit | 20,042 |
| Friedman randomisations and feature shuffles | 742–745 by comparison panel and 30,042–30,043 by explanation split |

Binary Relevance fits one binary classifier per condition. It can represent any subset of the six labels but does not explicitly model dependencies. [Configurations](results/stage3/configurations.csv) cross five learners, all 12 versus eight selected questions, and original versus undersampled training. The six targets are already binary, so there is no target-binning comparison. Binarising numeric inputs for Bernoulli Naive Bayes is part of that estimator.

Each training partition independently learns medians, scaling and one-hot levels. We apply log1p to unhealthy days after imputation. Missing categories have a separate code and unseen validation levels are ignored. The Bernoulli model compares numeric values with fitted training medians. Mutual information and 64-tree random forest importance rank original questions for each label, summing forest importance over dummy columns. The mean rank over both methods and six labels selects eight questions locally. Only identical training partitions share learned transformations. All ten outer splits retained the same eight questions, giving a mean pairwise Jaccard index of 1.000. Selection frequency and the 45 pairwise Jaccard values are descriptive. They never select the final inputs.

For the balancing comparison, a training class ratio ≥ 4 triggers random majority reduction to 2:1 for that label. Only diabetes and kidney disease met this rule in the outer training folds. Training priors before and after undersampling determine an odds adjustment for the output scores. Calibration remains uncertain. Validation and test distributions are never resampled. Identical inner fits for unaffected labels can be reused within the same split and candidate.

Optimise positive-class **macro-F1**. Each learner receives [two settings](results/stage3/search_grid.csv) on the same two inner folds. For each candidate, use pooled inner out-of-fold scores to tune one threshold per label from 0.01 to 0.99 by 0.01. Resolve ties toward 0.5, then the lower cutoff. Refit the winning candidate and score the outer validation rows once. The overall decision uses mean outer macro-F1 with the tie rule in the protocol. A difference of 0.002 is a practical reference for this exercise. It is not a clinical cutoff. Retune only the chosen configuration on development data and record the final choice before opening the holdout.

## Evidence and interpretation

- [Stage 3](results/stage3/) contains the cohort, split frequencies, balance counts, inner trials, best settings and thresholds, feature ranks and stability, fold scores and timings. Refit time includes preprocessing, applicable selection and the six estimators. Inference includes encoding. Incremental search time is affected by cached identical fits and is unsuitable for comparing stand-alone tuning costs. Five parallel workers were used. Two or one reduce memory use. More settings, labels or folds increase total training cost.
- [Stage 4](results/stage4/) contains mean ± sample SD across ten matched folds, all fold and condition metrics, co-occurrence summaries, seven boxplots, [critical differences](results/stage4/critical_difference.png) and [permutation importance](results/stage4/permutation_importance.png). Importance uses 4,000 validation cases per prespecified split with five shuffles per question. See the [report](results/stage4/recommendation.md) for the trade-offs and error analysis.
- Higher macro-F1, micro-F1, exact match and example-wise Jaccard are better. An empty prediction on an empty truth has Jaccard 1. Lower Hamming loss, ranking loss and coverage error are better. All metrics are fractions except coverage error, measured in labels. Ranking metrics use scores. Exact match requires all six binary decisions to be correct.
- Within each of four fixed feature and sampling panels, rank five learners by fold macro-F1. Use Friedman with a permutation reference, Holm correction over the four panels and Nemenyi comparisons within each panel. For the 20 paired feature and sampling contrasts report two-sided signed-rank tests, rank-biserial effects and Holm-adjusted p-values. Overlapping training sets and repeated respondents violate independence. These exploratory tests describe one study and cannot establish general superiority.

## Execution checks

The initial networked Jupyter kernel could not start in the execution environment. The notebooks ran in separate, fresh IPython processes using their original cell order. Stage 2 used the preinstalled environment and skipped the optional installation line. No model fit was dropped. For Stage 3, all 400 inner candidate summaries were complete and the selected candidate in every case maximised inner macro-F1. For Stage 4, independent calculations reproduced all 1,400 fold metric values, including score ties and empty label sets. The 20 signed-rank p-values matched SciPy. The final model and thresholds were checked against a copy of the pre-test development selection.

The validation pass and the locked pass reproduced the same nine figures. Running times vary with available CPU resources. Aggregate timings refer to the first training run. The holdout is used only once, then replays use its aggregate receipt. Never tune a new configuration on the reported test results.

## Sources and AI assistance

- Thieu, V. (2026). [Harmonized Chronic Disease Data from US health surveys, v0.2.2](https://doi.org/10.5281/zenodo.24987430). Original CDC BRFSS annual documentation and coding are linked above. This analysis selects a subset and transforms predictors.
- Sechidis, K., Tsoumakas, G., & Vlahavas, I. (2011). On the stratification of multi-label data. [Iterative stratification implementation](https://github.com/trent-b/iterative-stratification).
- Demšar, J. (2006). [Statistical comparisons of classifiers over multiple data sets](https://www.jmlr.org/papers/v7/demsar06a.html). JMLR, 7, 1–30. Our blocks are dependent folds of one survey, a limitation relative to the paper's independent datasets.
- Documentation for [scikit-learn thresholds](https://scikit-learn.org/stable/modules/classification_threshold.html), [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html), [SciPy Friedman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html) and [Wilcoxon signed ranks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html). The notebook implements the signed-rank sign enumeration explicitly.
- **Appendix disclosure.** OpenAI ChatGPT and Codex assisted with experiment design, Python code and notebook drafting, execution, checks, statistical comparisons, figures, interpretation and documentation. The team should verify the implementation and results and record its own contributions before submission.
