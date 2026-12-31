# D4 crop classification recommendation

Use **Histogram gradient boosting (variant C)** with 174 predictors and training-only SMOTE. Across ten matched folds, macro F1 averaged 98.89% (SD 0.28 percentage points). Peas recall was 99.76% and Broadleaf recall was 99.29%. Broadleaf precision was 92.56%.

The runner-up was Random Forest (C) at 98.50% macro F1. Mean batch prediction time was 0.435 s for the leader and 0.087 s for the runner-up. These measurements exclude preprocessing.

The Nemenyi comparison gave adjusted p = 0.708. The rank gap fell below the 5% critical difference.

Treat these results as exploratory. Training folds overlap and nearby pixels can share field conditions. The preliminary holdout had already been inspected and was excluded. Test on spatially separate fields before applying the model to a new region.
