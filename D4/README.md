# D4 · Classifying crops near Winnipeg

[Project overview](../README.md) · [Board card](https://github.com/users/skadjei/projects/3/views/1?pane=issue&itemId=362962000) · [Evaluation evidence](results/stage4/recommendation.md)

**Done** · smorttey and EricYoung777

Histogram gradient boosting with 174 inputs and training-only SMOTE reached **0.9889 macro-F1** across ten folds. Random Forest reached 0.9850 and predicted faster. Nearby pixels may share field conditions. The team excluded the previously inspected holdout from final evaluation. Separate fields are needed to test geographic generalisation.

| Run in order | Prepare | Train | Evaluate |
|---|---|---|---|
| GitHub | [Stage 2](D4_Stage2.ipynb) | [Stage 3](D4_Stage3_Model_Training.ipynb) | [Stage 4](D4_Stage4_Evaluation.ipynb) |
| Colab | [Stage 2](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D4/D4_Stage2.ipynb) | [Stage 3](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D4/D4_Stage3_Model_Training.ipynb) | [Stage 4](https://colab.research.google.com/github/skadjei/CSCD613-Mini-Capstone/blob/main/D4/D4_Stage4_Evaluation.ipynb) |

Use the setup instructions below for data, local modules and saved files. Colab opens the notebook only.

The task is to identify seven crops from radar and optical measurements taken near Winnipeg, Canada. Cleaning left **325,770 observations and 174 predictors**. The notebook selects 20 predictors separately in each training fold. Ten appeared in all ten splits.

[Open the notebook](D4_Stage2.ipynb) · [Preprocessing module](d4_pipeline.py) · [Feature stability](results/D4_Feature_Stability.csv) · [Imbalance comparison](results/D4_Imbalance_Comparison.csv)

## Stage 2 · Run in Colab or Jupyter

1. Download [D4_Stage2.ipynb](D4_Stage2.ipynb) and upload it to [Colab](https://colab.research.google.com/), or open it in Jupyter with `D4/` as the working directory. Allow roughly 2 GB of free disk space and 4 GB of RAM.
2. Start a fresh Python kernel. The first code cell includes an optional installation command. If you use it, restart the kernel before running the notebook.
3. Run all cells in order. The notebook downloads the UCI data automatically. For offline use, put the [original ZIP](https://archive.ics.uci.edu/static/public/525/crop+mapping+using+fused+optical+radar+data+set.zip) in the working directory without renaming it.
4. The first six code cells recreate the cleaned, unscaled data. Continue through sections 9–12 for repeated validation, feature stability, distribution checks and resource measurements.

The recorded run used Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.7.2, Matplotlib 3.10.7 and psutil 7.1.3.

## Reuse the preprocessing in Stage 3

Run this example from `D4/` with NumPy, pandas, SciPy and scikit-learn (1.6 or later). [d4_pipeline.py](d4_pipeline.py) works independently of the notebook. It looks for `d4_stage2/crop_clean_174.npz` first, then the original UCI ZIP in the working directory. If neither is present, it downloads the ZIP to a temporary directory. It verifies the checksum before reading any ZIP. You can also pass a local path to `load_data`.

Use the **unscaled 174 predictors** as input. The earlier `crop_ready.npz` contains a fixed selection and cannot support selection within each fold. Source row IDs stay separate from the predictors.

The example compares both modes on the same first validation fold. With `select=None`, the model uses all 174 standardised predictors. With `select="combined"`, the pipeline selects 20 using ANOVA and Random Forest ranks, skipping predictors with absolute correlation of 0.95 or higher to an earlier choice.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import d4_pipeline as d4

X, y, source_ids = d4.load_data()
train, holdout = d4.outer_split(y)
fit, valid = next(d4.make_cv().split(train, y[train]))
tr, va = train[fit], train[valid]

classifier = RandomForestClassifier(
    n_estimators=64, max_depth=18, min_samples_leaf=2,
    max_samples=0.25, random_state=d4.SEED, n_jobs=4,
)
for mode in (None, "combined"):
    model = d4.make_model_pipeline(classifier, select=mode, n_jobs=4)
    model.fit(X[tr], y[tr])
    predictions = model.predict(X[va])
    names = model.named_steps["pre"].get_feature_names_out()
    score = f1_score(y[va], predictions, average="macro")
    print(f"{len(names)} predictors, validation macro F1 = {score:.5f}")
```

For all ten splits, iterate over `d4.make_cv().split(train, y[train])` and fit a fresh pipeline in each split. The splitter returns positions within `train`, so map them back to the cleaned rows as shown above. Keep the preliminary holdout out of model selection.

For class weighting, set `class_weight="balanced"` on a classifier that supports it. For SMOTE, fit `d4.CropPreprocessor` on the training fold, pass only its transformed training rows and labels to `d4.smote_training`, then fit the classifier on the returned arrays. Apply the fitted preprocessor’s `transform` to the original validation rows. The pipeline does not oversample automatically.

For reproducible tie-breaking, set `n_jobs=1` on the final Random Forest classifier. With parallel prediction, the order in which the forest adds tree probabilities can change the winning class in a near tie. In the second fold of the first repeat, one such prediction changed macro F1 from 0.98633 to 0.98632.

Run `python -m unittest -v test_d4_pipeline` from `D4/` for the [offline tests](test_d4_pipeline.py). They use synthetic data and require no download.

## Stage 3 · Model training

[Training notebook](D4_Stage3_Model_Training.ipynb) · [Training functions](d4_training.py) · [Configurations](results/stage3/configurations.csv) · [Tuning trials](results/stage3/tuning.csv) · [Outer folds](results/stage3/fold_scores.csv)

Each of the five learners used the same four variants and ten outer splits, for **400 tuning fits and 200 outer refits**. The learners were multinomial logistic regression, Gaussian Naive Bayes, a decision tree, Random Forest and histogram gradient boosting. Macro F1 gave every crop equal weight.

| Variant | Inputs | Training distribution |
|---|---:|---|
| A | 174 | Observed |
| B | 20 | Observed |
| C | 174 | Multiclass SMOTE |
| D | 20 | Multiclass SMOTE |

Within each outer training fold, two candidates per learner and variant competed on the same stratified inner split of 20,000 fit and 10,000 validation rows. This capped search budget limits tuning precision, particularly for Broadleaf. The winner was refitted on all 208,492 or 208,493 outer training rows before scoring the original validation rows once. Scaling, ANOVA, forest ranking and neighbour searches were fitted separately inside the appropriate training partition. All 200 outer feature ranks matched Stage 2.

**Run order**

1. Use Python 3.12 from the `D4/` directory. See the [recorded versions](results/stage3/environment.json). In a fresh Jupyter environment run `python -m pip install -r requirements-training.txt`. Run Stage 2 first to create the five local inputs listed below.
2. Open the Stage 3 notebook and run every cell. Allow about 5 GiB for local checkpoints. The notebook checks the saved Stage 2 membership and resumes complete matching folds. Set `RESUME = False` for a cold run. Run `python -m unittest -v test_d4_pipeline test_d4_training` for six offline tests.
3. Reuse `.d4_runs/` only on the machine doing the calculation. It contains matrices, probabilities and labels. Keep it and `d4_stage2/` out of Git. Only aggregate outputs belong in [results/stage3](results/stage3/).

Stage 2 supplies `crop_clean_174.npz`, `outer_split.npz`, `fold_membership.npz`, `D4_Fold_Features.csv` and `predictor_dictionary.csv` under `d4_stage2/`. Model seeds run from 42 to 51. The 96-tree selector retains seed 42.

**Resource use.** The recorded run took about 522 seconds from creation of the first fold folder through the last model result on an 18-logical-CPU, 48 GiB Apple silicon machine. Preparation ran beside two model workers. Peak sampled RSS for one process was 2,544 MiB. This excludes concurrent workers. Full-width SMOTE averaged 37.95 seconds per outer fold versus 0.36 seconds for 20 inputs. Sharing prepared matrices across learners avoided repeating that cost. The notebook runs folds sequentially by default, so elapsed time will vary. See the [preprocessing profile](results/stage3/preprocessing.csv), [class counts](results/stage3/class_counts.csv) and [selected inputs](results/stage3/selected_inputs.csv).

## Stage 4 · Evaluation and recommendation

[Evaluation notebook](D4_Stage4_Evaluation.ipynb) · [All six metrics](results/stage4/model_summary.csv) · [Per-crop scores](results/stage4/class_report.csv) · [Report recommendation](results/stage4/recommendation.md)

**Use histogram gradient boosting with 174 inputs and training-only SMOTE for this study.** It had the highest mean macro F1 across the ten matched folds. The 20-input forest is a lower-cost option when acquiring or processing the full feature set is impractical.

| Configuration | Macro F1 ± SD | Peas recall | Broadleaf recall | Mean fit | Mean prediction |
|---|---:|---:|---:|---:|---:|
| C · Gradient boosting | 98.89 ± 0.28% | 99.76% | 99.29% | 9.94 s | 0.435 s |
| C · Random Forest | 98.50 ± 0.14% | 99.83% | 99.56% | 8.62 s | 0.087 s |
| B · Random Forest | 98.19 ± 0.25% | 99.03% | 93.68% | 1.17 s | 0.083 s |

Times exclude shared preprocessing. Prediction covers roughly 52,000 validation rows. The leading model's Broadleaf precision was 92.56%, compared with 88.24% for the runner-up. Random Forest was more stable and predicted faster. In variant C, the top two learners' mean ranks differed by 0.90, below the 1.93 critical difference (Nemenyi adjusted p = 0.708). The results do not establish a statistically significant advantage over Random Forest.

Balancing improved full-width boosting macro F1 in all ten folds by **5.31 percentage points on average** (paired Wilcoxon, Holm p = 0.0391). One 20-feature boosting fit without SMOTE misclassified 2,070 Wheat observations as Broadleaf, reducing macro F1 on that fold to 84.05%. This fold remains in the comparison.

![Distribution of validation macro F1 across the four variants and five learners](results/stage4/fold_distributions.png)

LR is multinomial logistic regression, NB Gaussian Naive Bayes, DT a decision tree, RF Random Forest and GB histogram gradient boosting.

- [Confusion matrix](results/stage4/confusion_matrix.png) pools two predictions per development observation. Wheat and Oats accounted for 1,510 two-way errors.
- [Mean ranks and critical differences](results/stage4/critical_difference.png) accompany the [Friedman tests](results/stage4/friedman.csv), [Nemenyi comparisons](results/stage4/nemenyi.csv) and [paired Wilcoxon tests](results/stage4/paired_wilcoxon.csv).
- [Feature sensitivity](results/stage4/feature_sensitivity.png) uses a balanced training probe. The 14 July VV radar measurement showed the largest average decline among repeatedly probed inputs. Effects depend on correlated measurements and the chosen sample.

**Reproduce the evaluation.** Run Stage 4 after Stage 3 for direct scoring. On a fresh checkout, Stage 4 regenerates the summaries, tests and figures from [fold metrics](results/stage4/fold_metrics.csv) and [confusion counts](results/stage4/fold_confusion.csv). Recomputing the probability-based AUC requires local predictions. The original holdout informed an earlier comparison and remains excluded. Repeated folds overlap, and nearby pixels may share field conditions. Treat significance tests as exploratory and evaluate on spatially separate fields before deployment.

## Preprocessing procedure

### 1. Download and verify the dataset

The [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/525/crop) provides *Crop mapping using fused optical-radar data set* (2020), [DOI 10.24432/C5G89D](https://doi.org/10.24432/C5G89D), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebook checks the ZIP file’s SHA-256 digest against the original download and reads `WinnipegDataset.txt` directly from the archive.

### 2. Inspect the records and sensors

Pandas confirmed 325,834 records and 175 columns. The predictors comprise 98 UAVSAR radar measurements and 76 RapidEye optical measurements from two acquisition dates.

| Sensor | Acquisition date | Feature IDs | Count |
| --- | --- | --- | ---: |
| Radar | 5 July 2012 | f1–f49 | 49 |
| Radar | 14 July 2012 | f50–f98 | 49 |
| Optical | 5 July 2012 | f99–f136 | 38 |
| Optical | 14 July 2012 | f137–f174 | 38 |

### 3. Identify the crop label

The target column `label` uses codes 1–7 for the crops listed in step 7. The codes are categories with no numerical order. Only `f1` through `f174` enter the predictor matrix. Source row IDs support traceability and never enter the model.

### 4. Clean the data and resolve conflicting labels

- **Missing and invalid values.** The audit found no missing or infinite values, invalid crop codes or duplicate complete rows. On both dates, the normalised difference vegetation index (NDVI) agreed with the calculation from red and near-infrared bands within 0.0001.
- **Conflicting labels.** In 32 pairs, all 174 predictors matched but the crop labels differed. The conflicts involved Soybeans and Oats (25 pairs), Corn and Broadleaf (5), and Canola and Wheat (2). With no field records to resolve them, the notebook excluded both rows of each pair and logged the 64 source positions locally.
- **Extreme values.** All 61 readings with an absolute enhanced vegetation index (EVI) above 10 came from Canola. The threshold flagged unusual readings without establishing a measurement error. Removing them would have affected one crop disproportionately. The analysis retained them and recorded the flags. No fold selected the affected feature, `f145`.

Section 10 of the notebook summarises all 174 predictors and shows histograms and boxplots for representative radar and optical measurements.

### 5. Plot the seven crop classes

Wheat accounts for 26.11% of the cleaned observations. Peas and Broadleaf together account for only 1.45%. Orange bars identify crops with less than 2% of the total.

![Cleaned crop counts range from 85,072 Wheat records to 1,138 Broadleaf records. Exact counts appear in step 7.](results/D4_Class_Distribution.png)

### 6. Measure the class imbalance

Wheat outnumbered Broadleaf by 85,072 to 1,138, a ratio of **74.76 to 1**. Inverse-frequency weighting gives every crop equal total training weight while keeping all observations. Step 13 compares this approach with an unweighted baseline and multiclass SMOTE.

### 7. Split the data and calculate training weights

A stratified split with seed 42 assigned 80% of the cleaned records to training and 20% to the holdout. Each class weight equals the training total divided by seven times that crop’s training count. The table gives the original split. Stage 2 recalculates the weights within each training fold.

| Code | Crop | Raw | Clean | Training | Holdout | Weight |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Corn | 39,162 | 39,157 | 31,326 | 7,831 | 1.188 |
| 2 | Peas | 3,598 | 3,598 | 2,878 | 720 | 12.936 |
| 3 | Canola | 75,673 | 75,671 | 60,537 | 15,134 | 0.615 |
| 4 | Soybeans | 74,067 | 74,042 | 59,234 | 14,808 | 0.629 |
| 5 | Oats | 47,117 | 47,092 | 37,674 | 9,418 | 0.988 |
| 6 | Wheat | 85,074 | 85,072 | 68,057 | 17,015 | 0.547 |
| 7 | Broadleaf | 1,143 | 1,138 | 910 | 228 | 40.913 |
|  | Total | 325,834 | 325,770 | 260,616 | 65,154 | — |

**Stage 2 validation.** The notebook uses only the 260,616 training records for five stratified folds repeated twice with seed 42. Each record appears in validation once per repeat. The notebook repeats steps 8–12 inside each fold, fitting every transformation and ranking on the training portion alone. The figures in those steps describe the original training split for reference.

### 8. Check for correlated predictors

The notebook calculated Pearson’s correlation coefficient for every distinct pair of predictors. It flagged pairs with an absolute correlation of at least 0.95.

| Sensor combination | Pairs tested | Pairs flagged | Largest absolute correlation |
| --- | ---: | ---: | ---: |
| Radar and radar | 4,753 | 81 | 1.0000 |
| Optical and optical | 2,850 | 36 | 1.0000 |
| Radar and optical | 7,448 | 0 | 0.7306 |
| Total | 15,051 | 117 | — |

All 117 flagged pairs came from within a sensor family. The strongest cross-sensor pair was `f15` and `f121`, both from 5 July, with a correlation of −0.731.

### 9. Standardise the predictors

The mean blue-band value was 0.00538 on 5 July and 6,154.98 on 14 July. To handle these different scales, `StandardScaler` estimated each predictor’s mean and standard deviation in training batches. The notebook subtracted the training mean from each value and divided by the training standard deviation. It checked for means near zero and standard deviations near one, then applied the same fitted parameters to the validation rows.

### 10. Rank predictors with the ANOVA F-test

The one-way analysis of variance (ANOVA) F-test compares variation between crop means with variation within crops. Scikit-learn’s `f_classif` scored all training rows in blocks of 16 predictors. A higher F-statistic indicates stronger separation of crop means for that predictor.

### 11. Estimate Random Forest feature importance

A class-weighted Random Forest ranked predictors by their average reduction in node impurity. It used 96 trees, a maximum depth of 18 and at least two observations per leaf. Each tree drew a bootstrap sample equal to 25% of the training set.

| Ranking method | 1st | 2nd | 3rd | 4th | 5th |
| --- | --- | --- | --- | --- | --- |
| ANOVA F-test | f102 | f89 | f95 | f100 | f140 |
| Random Forest | f52 | f102 | f94 | f90 | f76 |

The 5 July red-edge band (`f102`) ranked first in ANOVA and second in the forest. The radar measurement `f52` ranked first in the forest and 25th in ANOVA.

### 12. Select 20 predictors and check stability

The notebook averaged the two ranks, breaking ties by forest rank and then column number. It skipped any candidate with an absolute correlation of 0.95 or more with an already selected predictor. For example, `f90` ranked fourth in the forest but correlated at 0.970 with the higher-ranked `f89`, so the procedure kept `f89`.

The preset limit of 20 reduced 32-bit predictor storage by 88.5%, from 216.2 MiB to 24.9 MiB. The original reference set contained 14 radar and 6 optical features, with a maximum absolute correlation of 0.948.

<details>
<summary>View the 20 reference predictors and their ranks</summary>

Lower ranks indicate stronger performance. Tied scores receive their average rank. The reference list does not determine the features used in validation.

| ID | Measurement | Sensor | Date | ANOVA rank | Forest rank | Mean rank |
| --- | --- | --- | --- | ---: | ---: | ---: |
| f102 | Redge | Optical | 5 Jul | 1 | 2 | 1.5 |
| f89 | krogks | Radar | 14 Jul | 2 | 8 | 5 |
| f140 | Redge | Optical | 14 Jul | 5 | 7 | 6 |
| f138 | G | Optical | 14 Jul | 11 | 6 | 8.5 |
| f94 | freevol | Radar | 14 Jul | 21 | 3 | 12 |
| f52 | sigVV | Radar | 14 Jul | 25 | 1 | 13 |
| f75 | l2 | Radar | 14 Jul | 17 | 14 | 15.5 |
| f88 | paulgamma | Radar | 14 Jul | 23.5 | 10 | 16.75 |
| f1 | sigHH | Radar | 5 Jul | 10 | 25 | 17.5 |
| f25 | l1 | Radar | 5 Jul | 22 | 21 | 21.5 |
| f27 | l3 | Radar | 5 Jul | 33 | 11 | 22 |
| f74 | l1 | Radar | 14 Jul | 27 | 20 | 23.5 |
| f40 | krogks | Radar | 5 Jul | 7 | 40 | 23.5 |
| f50 | sigHH | Radar | 14 Jul | 14 | 39 | 26.5 |
| f129 | MeanPC2 | Optical | 5 Jul | 31 | 23 | 27 |
| f4 | sigRR | Radar | 5 Jul | 26 | 33 | 29.5 |
| f64 | Rvv | Radar | 14 Jul | 51 | 9 | 30 |
| f113 | NDVIre | Optical | 5 Jul | 45 | 17 | 31 |
| f3 | sigVV | Radar | 5 Jul | 34 | 49 | 41.5 |
| f157 | TVI | Optical | 14 Jul | 55 | 30 | 42.5 |

</details>

**Stability across ten splits.** The [feature stability table](results/D4_Feature_Stability.csv) covers all 174 candidates. Across 200 selections, 34 distinct predictors appeared. Four optical features (`f102`, `f140`, `f138`, `f129`) and six radar features (`f1`, `f52`, `f40`, `f25`, `f64`, `f4`) appeared in every split.

The sensors helped distinguish different crops. The median 5 July red-edge value was 0.192 for Canola and 0.097 for Wheat. Corn and Wheat had nearly identical red-edge medians (0.098 and 0.097), while their median 14 July VV radar returns differed (−12.657 and −20.648).

## Evaluation and outputs

### 13. Compare imbalance treatments

**Stage 2 repeated validation.** Each split used the same validation rows and the same 20 selected predictors for all three treatments. The final classifiers were 64-tree forests. Multiclass SMOTE interpolated between same-class neighbours only in the training portion, bringing each class up to the majority count. Validation records kept their original distribution.

The [imbalance comparison](results/D4_Imbalance_Comparison.csv) reports means and sample standard deviations as proportions. The table shows mean percentages across ten splits. Macro F1 averages the seven class F1 scores equally. Balanced accuracy averages the seven recalls. Recall measures the share of a crop’s records that the model identified correctly.

| Final forest fit | Macro F1 | Balanced accuracy | Peas recall | Broadleaf recall |
|---|---:|---:|---:|---:|
| Unweighted | 98.38% | 98.41% | 99.17% | 95.00% |
| Class weighting | 98.30% | 98.46% | 99.22% | 95.05% |
| Multiclass SMOTE | 97.75% | 99.06% | 99.72% | 99.07% |

SMOTE raised Broadleaf recall by 4.07 percentage points over the unweighted baseline. The unweighted forest achieved the highest macro F1. The choice depends on how costly it is to miss the rarer crops.

<details>
<summary>Preliminary Stage 1 holdout results</summary>

Two 64-tree forests used the same 20 reference predictors and 65,154 holdout rows. Only the final training weights differed. These scores are preliminary because the holdout already informed a comparison.

| Measure | Unweighted | Weighted |
| --- | ---: | ---: |
| Macro F1 | 98.57% | 98.37% |
| Balanced accuracy | 98.55% | 98.48% |
| Peas recall | 99.44% | 100.00% |
| Broadleaf recall | 95.18% | 93.86% |

Weighting identified four more Peas observations (720 versus 716) and three fewer Broadleaf observations (214 versus 217). Both overall scores fell slightly.

</details>

**Spatial limitation.** UCI provides no field IDs or coordinates. Nearby pixels from one field may occur in both training and validation sets, so these estimates may be optimistic for unseen farms. When field identifiers become available, keep whole fields together during splitting.

### 14. Measure processing time and memory

The notebook processed 56,695,116 predictor values in 17 chunks of up to 20,000 rows. It used a disk-backed matrix, incremental scaling and 32-bit training arrays. Python timed each stage and `psutil` sampled resident memory every 50 milliseconds.

| Measurement | Stage 1 reference | Stage 2 rerun |
|---|---:|---:|
| Timed work with a cached ZIP | 32.03 s | 148.97 s |
| Peak sampled process memory | 1,322.8 MiB | 1,901.8 MiB |
| One 64-bit predictor chunk | 26.6 MiB | 26.6 MiB |
| Parallel workers | 4 | 10 |

Stage 1 spent 20.01 seconds (62.5%) ranking predictors with the forest. Stage 2 included the full cleaned export and ten validation splits. Repeated selection took 76.23 seconds and the three imbalance treatments together took 50.47 seconds. The runs performed different work.

Timing excludes the download, imports and charts. Memory includes mapped pages and temporary arrays. Short spikes can fall between samples. Forest training still requires the training matrix in memory. Larger surveys could use Dask or PySpark to process regional partitions.

### 15. Export and verify the results

Each run writes to `d4_stage2/` in the working directory. The notebook reloads both data archives and checks the saved arrays against their in-memory values.

| Local output | Purpose |
|---|---|
| `crop_clean_174.npz` | **Starting point for subsequent modelling.** All 325,770 rows with unscaled predictors, labels, feature IDs and zero-based source row IDs. |
| `outer_split.npz` and `fold_membership.npz` | Recreate the original split and both rounds of validation. |
| `crop_ready.npz` | Earlier 20-feature reference with scaled arrays, labels, row positions, weights and scaling parameters. |
| `D4_Predictor_Summary.csv` and `resource_profile.csv` | Inspect distributions and per-stage processing costs. |
| `D4_Fold_Features.csv` and `D4_Fold_Scores.csv` | Verify the 20 selections per split and the 30 diagnostic fits. |

Keep downloaded data, row-level exports and split indices out of Git. Stage 3 compares five models on all versus selected predictors and repeats feature selection inside each training fold.


## Documentation credit

OpenAI Codex assisted with the repository documentation and review checks. Record this in the report appendix.
