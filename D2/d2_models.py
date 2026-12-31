"""D2 (MEPS 2022) Stage 3/4 helpers: data recreation, binned estimators, scorers, algorithms and search spaces.

Builds on d2_pipeline.py from Stage 2 (cleaning, preprocessor, binning, in-fold feature selector).
Leakage rule: bin edges, preprocessing, feature selection and tuning are all learned inside the data
passed to fit(), so in nested CV they only ever see the (inner or outer) training part.
"""
import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

import d2_pipeline as d2

SEED = d2.SEED
URL = "https://meps.ahrq.gov/data_files/pufs/h243/h243dta.zip"
DIGEST = "7fc534de09eff5fd81facb74d61511d322ebe8bc45af7b75441204fcaf9fb454"
METHODS = {"equal_frequency": "Equal frequency", "log_kmeans": "log1p + K-means"}


# ----------------------------------------------------------------------------- data
def load_meps(zip_path="h243dta.zip", dta="h243.dta"):
    """Download (once), verify and read the 22 needed columns; return the cleaned adult data."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        with urlopen(URL, timeout=180) as r:
            zip_path.write_bytes(r.read())
    if hashlib.sha256(zip_path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected file digest: AHRQ may have revised HC-243.")
    if not Path(dta).is_file():
        with zipfile.ZipFile(zip_path) as z:
            z.extract(dta)
    raw = pd.read_stata(dta, convert_categoricals=False, columns=[d2.ID, d2.TARGET] + d2.PREDICTORS)
    return d2.clean(raw)


def deciles(y):
    """Spending deciles used only to stratify splits (ties broken by order, as in Stage 2)."""
    return pd.qcut(pd.Series(y).rank(method="first"), 10, labels=False).to_numpy()


def stage2_split(df):
    """Recreate exactly the Stage 2 hold-out split and the 10 outer CV folds (seed 42)."""
    X = df[d2.PREDICTORS]
    y = df[d2.TARGET].to_numpy(float)
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.20, stratify=deciles(y),
                                           random_state=SEED)
    X_train, X_test = X.iloc[idx_train].reset_index(drop=True), X.iloc[idx_test].reset_index(drop=True)
    y_train, y_test = y[idx_train], y[idx_test]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    folds = list(cv.split(X_train, deciles(y_train)))
    return X_train, X_test, y_train, y_test, folds


def check_folds_match(folds, path="d2_results/cv_folds.csv.gz"):
    """Confirm the recreated folds are the ones saved in Stage 2."""
    saved = pd.read_csv(path)
    for k, (tr, va) in enumerate(folds):
        s = saved[saved.fold == k]
        if not (np.array_equal(np.sort(s.train_row[s.role == "train"]), np.sort(tr)) and
                np.array_equal(np.sort(s.train_row[s.role == "validation"]), np.sort(va))):
            return False
    return True


def inner_splits(y, n_splits=3, seed=SEED):
    """Stratified (on spending deciles) inner folds for tuning, built from the outer training part only."""
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), deciles(y)))


# ----------------------------------------------------------------------------- binned estimators
class BinnedClassifier(BaseEstimator):
    """Learns the bin edges from the y it is fitted on (continuous US$), then trains a classifier on the bins.
    predict() returns class 0/1/2. Because the edges are learned in fit(), they are refitted inside every
    inner and outer training fold automatically."""

    def __init__(self, estimator=None, method="equal_frequency"):
        self.estimator, self.method = estimator, method

    def fit(self, X, y):
        self.edges_ = d2.fit_bins(y, self.method)
        self.estimator_ = clone(self.estimator).fit(X, d2.apply_bins(y, self.edges_))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def bins(self, y):
        return d2.apply_bins(y, self.edges_)


class BinnedRegressor(BaseEstimator):
    """Regress-then-bin: fit a regressor on log1p(US$), then cut its predictions with bin edges learned from
    the same training targets. This treats the target as continuous and is compared with the classifiers."""

    def __init__(self, estimator=None, method="equal_frequency"):
        self.estimator, self.method = estimator, method

    def fit(self, X, y):
        self.edges_ = d2.fit_bins(y, self.method)
        self.estimator_ = clone(self.estimator).fit(X, np.log1p(y))
        return self

    def predict_dollars(self, X):
        return np.expm1(self.estimator_.predict(X)).clip(min=0)

    def predict(self, X):
        return d2.apply_bins(self.predict_dollars(X), self.edges_)

    def bins(self, y):
        return d2.apply_bins(y, self.edges_)


def macro_f1_scorer(est, X, y):
    """Tuning score: macro-F1 on the bins defined by the fitted estimator's own (training) edges."""
    return f1_score(est.bins(y), est.predict(X), average="macro")


def all_metrics(y_true_bins, y_pred):
    return {"Macro-F1": f1_score(y_true_bins, y_pred, average="macro"),
            "Balanced accuracy": balanced_accuracy_score(y_true_bins, y_pred),
            "QWK": cohen_kappa_score(y_true_bins, y_pred, weights="quadratic"),
            "MAE (bins)": float(np.abs(np.asarray(y_true_bins) - np.asarray(y_pred)).mean())}


def conf_counts(y_true_bins, y_pred):
    return confusion_matrix(y_true_bins, y_pred, labels=[0, 1, 2]).ravel().tolist()


# ----------------------------------------------------------------------------- algorithms
ALGORITHMS = {
    "LR": "Multinomial logistic regression",
    "KNN": "k-nearest neighbours",
    "RF": "Random forest",
    "GB": "Gradient boosting (HistGradientBoosting)",
    "MLP": "Multilayer perceptron",
}
FAMILY = {"LR": "Linear", "KNN": "Distance-based", "RF": "Tree ensemble (bagging)",
          "GB": "Tree ensemble (boosting)", "MLP": "Neural network", "REG": "Regression on log1p, then binned"}


def base_classifier(name):
    return {
        "LR": LogisticRegression(max_iter=3000, random_state=SEED),
        "KNN": KNeighborsClassifier(),
        "RF": RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=SEED),
        "GB": HistGradientBoostingClassifier(max_iter=400, early_stopping=True, validation_fraction=0.1,
                                             n_iter_no_change=20, random_state=SEED),
        "MLP": MLPClassifier(max_iter=400, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                             random_state=SEED),
    }[name]


SPACES = {   # every algorithm gets the same budget: N_ITER random draws from its space
    "LR": {"C": loguniform(1e-3, 1e2), "class_weight": [None, "balanced"]},
    "KNN": {"n_neighbors": randint(5, 151), "weights": ["uniform", "distance"], "p": [1, 2]},
    "RF": {"max_depth": [None, 8, 12, 16, 24], "min_samples_leaf": randint(1, 31),
           "max_features": ["sqrt", 0.3, 0.5], "class_weight": [None, "balanced_subsample"]},
    "GB": {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(15, 64),
           "min_samples_leaf": randint(20, 201), "l2_regularization": loguniform(1e-3, 10),
           "class_weight": [None, "balanced"]},
    "MLP": {"hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "alpha": loguniform(1e-5, 1e-1),
            "learning_rate_init": loguniform(1e-4, 1e-2)},
    "REG": {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(15, 64),
            "min_samples_leaf": randint(20, 201), "l2_regularization": loguniform(1e-3, 10)},
}


def make_estimator(name, method, select=None, variables=None):
    """Full leak-free estimator for one configuration.
    select="union" -> in-fold feature selection (Stage 2 FoldFeatureSelector) refitted at every fit.
    variables=list -> fixed variable subset (used only for the final model, with the Stage 2 stable subset)."""
    if name == "REG":
        pre = d2.make_preprocessor()
        reg = HistGradientBoostingRegressor(max_iter=400, early_stopping=True, validation_fraction=0.1,
                                            n_iter_no_change=20, random_state=SEED)
        return BinnedRegressor(Pipeline([("pre", pre), ("clf", reg)]), method)
    if variables is not None:
        sub = {g: [c for c in cols if c in variables] for g, cols in
               {"numeric": d2.NUMERIC, "ordinal": d2.ORDINAL, "nominal": d2.NOMINAL, "binary": d2.BINARY}.items()}
        pipe = Pipeline([("pre", d2.make_preprocessor(**sub)), ("clf", base_classifier(name))])
    else:
        pipe = d2.make_model_pipeline(base_classifier(name), select=select)
    return BinnedClassifier(pipe, method)


def search_space(name):
    return {f"estimator__clf__{k}": v for k, v in SPACES[name].items()}
