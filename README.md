# CSCD 613 · Supervised learning in healthcare and agriculture

**University of Ghana · Department of Computer Science · Machine Learning with Big Data Analytics**

Which model works best for each prediction problem, and how much do feature selection, target binning and class balancing change the answer? We compare five learners per dataset across 25 model–dataset pairs and at least 70 configurations before tuning and repeats.

[Project board](https://github.com/users/skadjei/projects/3/views/1) · [Team guide](TEAM.md) · [Group report](report/) · [Presentation](slides/)

## Find your dataset

Open the folder for data access, setup, modelling choices, metrics and deliverables. Open the task for the live checklist and assignees.

| Folder | Prediction problem | GitHub assignees | Minimum configurations | Task |
|---|---|---|---:|---|
| [D1](D1/) | FAOSTAT · continuous yield in kg/ha | MichaelKwabena and ekowdb| 10 | [Stages 3 & 4](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362959925) |
| [D2](D2/) | MEPS · three ordered spending bands | bbnoni and cinccinati | 20 | [Stages 3 & 4](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961571) |
| [D3](D3/) | UCI Diabetes · imbalanced binary classification | skadjei and yoselorm | 20+ | [Stages 3 & 4](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362961799) |
| [D4](D4/) | UCI Winnipeg · seven crop types, 174 predictors | smorttey and EricYoung777 | 10+ | [Stages 3 & 4](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362962000) |
| [D5](D5/) | HCDD · six simultaneous disease labels | Legacywave1 and andy111222 | 10+ | [Stages 3 & 4](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362962178) |

**Team deadline for Stages 3 and 4 — 31 December 2026 at 8:00 pm GMT (Ghana).** Each dataset has one card covering both stages. Move it to In Progress when work starts, link both commits and request review after both notebooks run successfully.

## Project roadmap

| Stage | What the team produces |
|---|---|
| 1 · Define the problem | Dataset registration, source, licence, prediction target and eligibility checks |
| 2 · Prepare data | A reproducible notebook covering exploration, cleaning, split design, imbalance and two feature selection methods from different families |
| 3 · Train and tune | Five tuned learners per dataset, search settings, fold scores and timing logs |
| 4 · Evaluate and explain | Metric tables, statistical comparisons, plots and a justified recommendation for each dataset |
| 5 · Report and present | One report, reproducible code, slides, contributions and individual peer assessments |

## Start here

1. Open your dataset folder above. Follow its **Colab** link or download the notebook and upload it to Colab. Private repository access may require GitHub authorisation.
2. For local work, clone the repository and open Jupyter from the dataset folder. Use a separate environment for each dataset because package requirements differ.
3. Run Stage 2 first. Keep training and evaluation in separate Stage 3 and Stage 4 notebooks. The folder guides distinguish existing files from planned outputs.

```bash
git clone https://github.com/skadjei/CSCD613-Mini-Capstone.git
cd CSCD613-Mini-Capstone
```

## Shared experiment rules

- Fix splits and seeds before learning transformations. Fit preprocessing, binning, selection and any resampling inside training splits only. Keep validation and test distributions unchanged.
- Compare all versus selected features on matching folds. Tune within training data using comparable search budgets. Report means and standard deviations, statistical evidence, runtime, interpretability and limitations. Follow the dataset guide for additional comparisons.
- Commit code, aggregate results and figures. Keep raw data, private records, credentials and individual predictions out of Git. Record versions and run instructions so another member can reproduce every table and plot.

## Final submission

Use the CSCD 613 Mini Capstone brief §§3–7 and Sessions 1–5 as the course references. Combine the five studies into a 25–35 page report in Word and PDF, excluding cover, references and appendices. Include a 200–250 word abstract, at least ten credible references, methodology, results, discussion, threats to validity and conclusions. Use 12-point type, 1.5 spacing and APA 7 or IEEE references.

Share the repository and tested environment with the lecturer. Cite data, libraries and adapted code. Declare AI assistance, including Codex documentation support. Include the signed contribution declaration and submit confidential peer assessments privately. Prepare 12–18 slides for a 15-minute presentation plus 5–10 minutes of questions. Every member presents.
