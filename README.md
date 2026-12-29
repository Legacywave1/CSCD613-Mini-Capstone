# CSCD 613 · Supervised learning in healthcare and agriculture

**University of Ghana · Department of Computer Science · Machine Learning with Big Data Analytics**

Which supervised learning algorithm works best for each of five prediction problems? We compare five learners per dataset and examine how feature selection, expenditure binning and class balancing affect performance. We choose a model for each problem using predictive quality, stability, computing cost and interpretability.

[Project board](https://github.com/users/skadjei/projects/3/views/1) · [Team guide](TEAM.md) · [Report](report/) · [Slides](slides/)

**Moving from Stage 2 to Stage 3?** Upload your preprocessing notebook to your D folder, link the commit on your board card and request a fresh run from a teammate. Use the checklist below before starting the full experiment. The board tracks live assignments and progress.

## Five datasets and prediction tasks

Open a folder for the team's work. Follow the source link to obtain the original data.

| Folder | Source and download | Prediction task |
|---|---|---|
| [D1](D1/) · Agriculture | [FAOSTAT QCL](https://www.fao.org/faostat/en/#data/QCL) · Export crop yield by area, crop and year. Record the filters and units. | Predict continuous yield in kg/ha. Verify unit conversions and exclude variables that directly reconstruct yield. |
| [D2](D2/) · Healthcare | [MEPS HC-243](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243) · Download the 2022 full-year file and codebook. Apply the documented adult filter. | Classify annual spending (`TOTEXP22`) as low, medium or high. Exclude expenditure components that reveal the total. |
| [D3](D3/) · Healthcare | [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) · Extract the encounter CSV and discharge code mapping. | Predict readmission within 30 days. Positive = `<30`. Negative = `>30` or `NO`. Keep each patient's encounters together. |
| [D4](D4/) · Agriculture | [UCI Winnipeg crop mapping](https://archive.ics.uci.edu/dataset/525/crop) · Download and extract the fused optical and radar observations. | Predict one of seven crop types. Keep all 174 predictors for the baseline and measure runtime and memory on the large dataset. |
| [D5](D5/) · Healthcare | [Harmonized Chronic Disease Data](https://www.kaggle.com/datasets/vanthieu/harmonized-chronic-disease-data) · Download the survey files and check the data dictionary. | Predict six chronic disease labels per person. Document the six fields and distinguish unknown responses from negative labels. |

## How to run the notebooks

1. Sign in with repository access. Download the relevant `.ipynb` from your D folder. In [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**. For example, open [D3 Stage 2](D3/D3_Stage2.ipynb).
2. Run the setup cells. If the notebook downloads its own data, use that loader. Otherwise extract the source files above, upload them to the runtime and set the input path in the notebook. Keep credentials, raw records and identifiable outputs out of GitHub.
3. Start a fresh runtime and run all cells in order. Check the input dimensions, target counts and split sizes against the dataset notes. Save aggregate tables and plots alongside the notebook in the relevant D folder.
4. For local work, clone the private repository and launch Jupyter from its root. Install the additional packages listed by your notebook in the same environment.

~~~bash
git clone https://github.com/skadjei/CSCD613-Mini-Capstone.git
cd CSCD613-Mini-Capstone
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell uses .venv\Scripts\Activate.ps1
python -m pip install jupyterlab pandas numpy scipy matplotlib seaborn scikit-learn imbalanced-learn
python -m jupyter lab
~~~

These are starter dependencies. Each owner should record the tested Python and package versions, input filenames, execution order and seeds. Consolidate the tested dependencies into a requirements or environment file before submission.

## Stage 1 · Define and register the problems

Each owner documents the source, citation, licence, unit of observation, inclusion rules, row count, predictor types, missingness and target distribution. Explain why the prediction matters and which features are available at prediction time. The group lead combines the five proposals in Appendix A and records approval.

## Stage 2 · Prepare data and review the pipeline

Use this checklist for every D folder. Explain any skipped step with evidence.

- [ ] Profile the data with summary statistics, distributions, correlations and target plots. Write one finding under each chart.
- [ ] Check duplicates, invalid values, missing codes, types and outliers. Record the effect of exclusions on sample size.
- [ ] Fix the splits before fitting transformations. Fit imputation, encoding, scaling, transformations, binning and feature selection on each training fold only. Apply the fitted transformations to validation and test data. Resample training rows only.
- [ ] Compare at least two feature selection methods from different families, such as mutual information and embedded tree importance. Retain the full-feature baseline. Report subset sizes, selection frequency across folds and what the predictors mean in healthcare or agriculture.
- [ ] Upload the runnable notebook, data instructions and aggregate checks. A reviewer reruns it, checks for leakage and records any corrections on the board.

**Stage 3 input:** reuse the split logic and unfitted pipeline from Stage 2. Refit inside every fold. A single globally scaled, selected or oversampled CSV would leak information into evaluation.

### Dataset-specific checks

- **D1** — Check repeated area–crop–year records and justify the split for the intended prediction setting. For future-year prediction, prevent training on later years.
- **D2** — Compare quantiles with clustering on log-transformed expenditure. Learn boundaries within each training fold, order the groups and justify three bins. Report class balance, performance and information lost compared with continuous prediction.
- **D3** — Document death and hospice exclusions, preserve “not tested” lab categories and encode age bands in order. Plot class counts and calculate the imbalance ratio. Compare identical learners with and without balancing. MAHAKIL is recommended in the brief. Document and justify any alternative taught in class.
- **D4** — Check that the label is separate from the 174 predictors. Report class counts, processing time, peak memory and any batching or sampling decisions.
- **D5** — Report average labels per row (cardinality), cardinality divided by six (density) and the number of distinct label combinations. Use iterative stratification and state the multi-label strategy for each learner, such as Binary Relevance or Classifier Chains.

## Stage 3 · Train and tune five learners per dataset

Choose five distinct approaches appropriate to the target, for example a linear model, nearest neighbours, a decision tree, a random forest and gradient boosting. Use regression variants for D1 and a documented multi-label strategy for D5. Give learners comparable tuning budgets. Save search ranges, best settings and fit and prediction times.

| Dataset | Minimum comparisons per learner | Configurations across five learners |
|---|---|---:|
| D1 | All vs selected features | 10 |
| D2 | All vs selected × two binning methods | 20 |
| D3 | All vs selected × original vs balanced training data | 20+ |
| D4 | All vs selected | 10+ |
| D5 | All vs selected | 10+ |

**Minimum total: 70 configurations** before repeats and tuning. Include additional subsets or balancing comparisons where applicable. Record one row per fold and configuration with dataset, learner, feature set, binning, balancing, repeat, fold, seed, parameters, scores and timing.

## Stage 4 · Evaluate and explain results

Use repeated cross-validation with identical splits across competing methods. Stratify classification folds, respect patient groups in D3 and use iterative stratification in D5. A shared starting design is five folds repeated twice with repeat seeds **42 and 43**. Record actual seeds and justify deviations. Tune within the training data, ideally with inner cross-validation. If reserving a final test set, use it only after model selection.

| Dataset | Required scores and figures |
|---|---|
| D1 | RMSE, MAE, R², adjusted R², residual plot and predicted vs actual plot |
| D2 | Macro-F1, balanced accuracy, quadratic weighted kappa, MAE on ordered bin indices and confusion matrix |
| D3 | MCC, ROC-AUC, PR-AUC, F1, G-mean, balanced accuracy, precision, recall, confusion matrix, ROC and precision–recall curves |
| D4 | Macro-F1, weighted F1, balanced accuracy, MCC, Cohen’s kappa, one-vs-rest ROC-AUC, per-class report and confusion matrix |
| D5 | Hamming loss, exact match, micro-F1, macro-F1, Jaccard index and ranking loss or coverage error |

1. Report mean ± standard deviation across runs and show fold scores with box or violin plots.
2. Compare learners with Friedman followed by Nemenyi and a critical difference diagram, or use Scott-Knott ESD. For paired comparisons such as balancing versus no balancing, use Wilcoxon signed-rank tests. Report effect sizes, p-values and multiple-comparison corrections where needed.
3. Defend one model per dataset using performance, statistical evidence, stability, speed and interpretability. Include an explanation plot for each winner, such as permutation importance.

## Stage 5 · Assemble, reproduce and present

- **Each owner** supplies a methods summary, results table, figures, limitations, citations and a short explanation of the winning model. A teammate reruns the code that generates each reported result.
- **Group lead and team** combine the [report](report/) in Word and PDF. Use 25–35 pages excluding cover, references and appendices, 12-point type, 1.5 spacing and APA 7 or IEEE. Include a 200–250 word abstract, introduction, related work with at least 10 credible references, datasets, methodology, results, discussion, threats to validity, conclusion and future work.
- **Reproducibility** — Include the repository link, tested environment, seeds, tuning grids and code for every table and figure. Confirm lecturer access. Cite datasets, libraries and adapted code. Declare AI support, including README drafting with ChatGPT/Codex, in an appendix.
- **Submission** — Include the signed contribution declaration (Appendix B). Submit confidential peer assessments (Appendix C) privately. Prepare [12–18 slides](slides/) for a 15-minute presentation plus 5–10 minutes of questions. Every member presents and should be able to explain the full pipeline.

Use the **CSCD 613 Mini Capstone Project** brief, sections 3–5, for the assessment requirements and confirm submission dates with the lecturer.
