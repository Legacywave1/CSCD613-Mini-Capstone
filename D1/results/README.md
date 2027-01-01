# D1 validation results

Each fold forecasts one year from 2012 through 2021. Match the fold numbers across the calendar, feature decisions and scores. MAE and RMSE are in kg/ha. The selection summary counts folds and is for reporting only.

## From the pilot to the final comparison

The files in this directory describe preprocessing and diagnostic runs. For the report use the [Stage 3 forecast table](stage3/fold_results.csv) and [Stage 4 model comparison](stage4/model_selection_table.csv). There are 100 model forecasts and ten persistence scores, one per configuration and year.

The [test comparison](stage4/final_test_scores.csv) covers 2022–2024. Persistence had the lowest MAE. The [recommendation](stage4/recommendation.md) discusses why large errors matter when considering k-NN. See the [D1 guide](../README.md) for the run order and review status.
