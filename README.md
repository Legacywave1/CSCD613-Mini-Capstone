# CSCD 613 · Supervised learning in healthcare and agriculture

**University of Ghana · Department of Computer Science · Machine Learning with Big Data Analytics**

[Project board](https://github.com/users/skadjei/projects/3/views/1) · [Stage 1 datasets](#stage-1-dataset-acquisition) · [Upload your work](#upload-your-work) · [Team guide](TEAM.md) · [Report](report/) · [Presentation](slides/) · [D3 review](https://github.com/skadjei/CSCD613-Mini-Capstone/pull/8)

Five studies compare how feature selection, class balancing and the choice of target affect supervised learning. Each study evaluates five learners. The main Stage 3 tables contain **100 model configurations plus three benchmarks**, each evaluated on ten splits or forecast years. That gives **1,030 outer evaluation records**. The separate D3 replication, finalist comparison and inner tuning runs are excluded from this count.

## Review status and evidence

The board tracks live progress. Click a status to open the assigned checklist or a record count to inspect the fold scores.

| Study | GitHub assignees | Stages 3–4 | Records |
|---|---|---|---:|
| [D1 · Crop yield](D1/) | MichaelKwabena and ekowdb | [Corrections](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362959925) | [110](D1/results/stage3/fold_results.csv) |
| [D2 · Spending bands](D2/) | bbnoni and cinccinati | [Done](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961571) | [220](D2/results/stage3/fold_results.csv) |
| [D3 · 30-day readmission](D3/) | skadjei and yoselorm | [Under Review](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961799) | [300](D3/results/stage3/fold_scores.csv) |
| [D4 · Crop mapping](D4/) | smorttey and EricYoung777 | [Done](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362962000) | [200](D4/results/stage3/fold_scores.csv) |
| [D5 · Chronic conditions](D5/) | Legacywave1 and andy111222 | [Corrections](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362962178) | [200](D5/results/stage3/fold_scores.csv) |

**Remaining work.** D1 has [documented the forecast choice](https://github.com/skadjei/CSCD613-Mini-Capstone/commit/5d7012c). Its board checklist and submission links still need confirmation. D5 needs executed evidence and checklist verification. D3’s integrated Stage 4 notebook is in [PR #8](https://github.com/skadjei/CSCD613-Mini-Capstone/pull/8) pending peer verification. D2 and D4 have completed review. The report and slide folders contain preparation guides.

## Findings from the submitted experiments

| Evidence | Validation result | Interpretation |
|---|---|---|
| [D1 · FAOSTAT](D1/results/stage4/recommendation.md) | Persistence MAE 535.58 kg/ha, k-NN 543.16 | Lower is better. Last year’s yield also won on test MAE. The team selected k-NN to study large errors. |
| [D2 · MEPS 2022](D2/results/stage4/recommendation.md) | Gradient boosting macro-F1 0.570 | Three bands based on log spending and K-means. Low includes zero and small positive amounts. Holdout macro-F1 was 0.575. |
| [D3 · Diabetes admissions](https://github.com/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/results/stage4/README.md) | Histogram gradient boosting AP 0.2310 | Matched finalist run under review. Holdout recall was 41.8% and precision was 21.3%. |
| [D4 · Winnipeg crops](D4/results/stage4/recommendation.md) | Histogram gradient boosting macro-F1 0.9889 | Seven crops and 174 inputs. Nearby pixels may make validation optimistic for new farms. |
| [D5 · HCDD](D5/results/stage4/recommendation.md) | Histogram gradient boosting macro-F1 0.5006 | Six simultaneous labels using Binary Relevance. Holdout macro-F1 was 0.5035. |

MAE measures absolute forecast error. Average precision (AP) summarises precision across recall levels. Macro-F1 weights classes or labels equally. Compare models within each dataset because the prediction tasks and metrics differ.

## Open notebooks in Google Colab

| Dataset | Prepare | Train | Evaluate |
|---|---|---|---|
| D1 | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D1/D1_Crop_Yield_Preprocessing.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D1/D1_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D1/D1_Stage4_Evaluation.ipynb) |
| D2 | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D2/D2_Medical_Expenditure_Preprocessing.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D2/D2_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D2/D2_Stage4_Evaluation.ipynb) |
| D3 | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D3/D3_Stage2.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/6fd3e12008dc1a83a369bab7e5988721fea79a62/D3/D3_Stage4_Evaluation.ipynb) |
| D4 | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D4/D4_Stage2.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D4/D4_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D4/D4_Stage4_Evaluation.ipynb) |
| D5 | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Chronic_Disease_Preprocessing.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D5/D5_Stage4_Evaluation.ipynb) |

Read the folder guide first. Colab opens individual notebooks. Supply the companion Python modules, source files and private working folders described in each guide. D3 training and evaluation point to the same reviewed code snapshot in PR #8.

## Project roadmap

| Stage | What the team produces |
|---|---|
| [1 · Dataset acquisition](#stage-1-dataset-acquisition) | Dataset registration, source, licence, prediction target and eligibility checks |
| 2 · Prepare data | A reproducible notebook covering exploration, cleaning, split design, imbalance and two feature selection methods from different families |
| 3 · Train and tune | Five tuned learners per dataset, search settings, fold scores and timing logs |
| 4 · Evaluate and explain | Metric tables, statistical comparisons, plots and a justified recommendation for each dataset |
| 5 · Report and present | One report, reproducible code, slides, contributions and individual peer assessments |

## Stage 1 Dataset acquisition

Each partnership maintains its own entry. The figures below come from the original submission form. All five partnerships reported that their datasets passed the eligibility checks. Follow the study links for the data actually used in modelling.

| Study and domain | Dataset and source | Rows at acquisition | Features | Prediction target | Passes rules? |
|---|---|---:|---|---|---|
| [D1 · Regression](D1/) · Agriculture | [FAOSTAT – Crops and Livestock Products (QCL)](https://www.fao.org/faostat/en/#data/QCL) | 5,000+ | About 10–14 | Continuous crop yield (kg/ha) or production (tonnes) | Yes |
| [D2 · Binned regression](D2/) · Healthcare | [AHRQ Medical Expenditure Panel Survey (MEPS) 2022 Full-Year Consolidated Data File (HC-243)](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243) | 17,909 adults out of 22,431 people | 20 selected from 1,420 available | `TOTEXP22`, total 2022 healthcare expenditure in US dollars | Yes |
| [D3 · Imbalanced binary classification](D3/) · Healthcare | [UCI Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) | 101,766 | 47 | Readmission within 30 days | Yes |
| [D4 · Multiclass classification and big data](D4/) · Agriculture | [UCI Crop Mapping Using Fused Optical-Radar Data Set](https://archive.ics.uci.edu/dataset/525/crop), Winnipeg, Canada | 325,834 | 174 | `label`, one of seven crop types | Yes |
| [D5 · Multilabel classification](D5/) · Healthcare | [HCDD – Harmonized Chronic Disease Data](https://www.kaggle.com/datasets/vanthieu/harmonized-chronic-disease-data), US surveys | 1,092,329 | 82 | Six condition labels per respondent | Yes |

### How the teams defined the targets

- **D1** ultimately forecast yield in kg/ha using eight inputs. Production was an alternative considered at acquisition.
- **D2** grouped spending into Low, Medium and High. The team compared equal-frequency bins with K-means on log-transformed spending and learned the boundaries within each training fold.
- **D3** coded `readmitted` as Yes for `<30` (11.2%) and No for `>30` or `NO` (88.8%). Excluding death and hospice discharges left 99,343 encounters.
- **D4** assigned each observation to corn, peas, canola, soybeans, oats, wheat or broadleaf.
- **D5** recorded diabetes, hypertension, kidney disease, depression, high cholesterol and obesity. The [modelling cohort](D5/results/stage3/cohort.json) came from a specific extract of 872,016 rows. Of 673,895 eligible respondents, the team sampled 150,000 and used 12 predictors.

## Start here

1. Open your dataset folder above. Follow its **Colab** link or download the notebook and upload it to Colab. Private repository access may require GitHub authorisation.
2. For local work, clone the repository and open Jupyter from the dataset folder. Use a separate environment for each dataset because package requirements differ.
3. Run Stage 2 first. Keep training and evaluation in separate Stage 3 and Stage 4 notebooks. For the D3 review, use the linked revision for both notebooks and keep the ten Stage 3 checkpoints.

```bash
git clone https://github.com/skadjei/CSCD613-Mini-Capstone.git
cd CSCD613-Mini-Capstone
```

## Upload your work

**The `main` branch is protected.** Use a pull request (PR) for every submission, including corrections. GitHub requires one approval and all review conversations to be resolved before merging. Force pushes and branch deletion are blocked on `main`. Administrators retain bypass access. Automated status checks are optional.

1. **Create a branch.** On GitHub, select `main`, type a new branch name such as `d3/stage4-results` and choose **Create branch**. Confirm that your new branch is selected.
2. **Upload your files.** If you worked in Colab, use **File → Download → Download .ipynb**. On GitHub, open your assigned D1–D5 folder and select **Add file → Upload files**. Put notebooks in the dataset folder and aggregate outputs in its results folders. Exclude raw records, credentials and private predictions.
3. **Commit to your branch.** Check the file paths, enter a short summary and select **Commit changes**. Repeat on the same branch for any other folders.
4. **Request review.** Choose **Compare & pull request** with `main` as the base. Describe what changed and how you verified it. Create the PR, request a teammate’s review, link the PR on your [project board](https://github.com/users/skadjei/projects/3/views/1) card and move it to **Under Review**.
5. **Finish the review.** Commit fixes to the same branch so the PR updates automatically. Resolve comments with your reviewer. Once approved and merged, verify the files on `main` and move the card to **Done** when its checklist is complete.

## Shared experiment rules

- Fix splits and seeds before learning transformations. Fit preprocessing, binning, selection and any resampling inside training splits only. Keep validation and test distributions unchanged.
- Compare all versus selected features on matching folds. Tune within training data using comparable search budgets. Report means and standard deviations, statistical evidence, runtime, interpretability and limitations. Follow the dataset guide for additional comparisons.
- Commit code, aggregate results and figures. Keep raw data, private records, credentials and individual predictions out of Git. Record versions and run instructions so another member can reproduce every table and plot.

## Final submission

Use the CSCD 613 Mini Capstone brief §§3–7 and Sessions 1–5 as the course references. Combine the five studies into a 25–35 page report in Word and PDF, excluding cover, references and appendices. Include a 200–250 word abstract, at least ten credible references, methodology, results, discussion, threats to validity and conclusions. Use 12-point type, 1.5 spacing and APA 7 or IEEE references.

Share the repository and tested environment with the lecturer. Cite data, libraries and adapted code. Declare AI assistance, including Codex documentation support. Include the signed contribution declaration and submit confidential peer assessments privately. Prepare 12–18 slides for a 15-minute presentation plus 5–10 minutes of questions. Every member presents.
