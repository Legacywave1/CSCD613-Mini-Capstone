"""D1 (FAOSTAT crop yield, Africa) Stage 3/4 helpers: data recreation, yield regressor wrapper, nested
rolling-origin tuning, learners and search spaces.

Builds on d1_pipeline.py from Stage 2 (panel, history features, preprocessor, forward folds, select_features).
Leakage rule: every learned step (imputation, scaling, encoding, feature selection, target transform, model)
is fitted on years before the year being predicted. Inner tuning splits are chronological too.
"""
import hashlib
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterSampler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import d1_pipeline as P

SEED = P.SEED
URL = "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_Africa.zip"
ZIP = "Production_Crops_Livestock_E_Africa.zip"
SHA256 = "4d8e2e50fbae5458db6bc150a192e4a88d528aedfa56ec4bb0b758478be9a0ec"   # release used (Dec 2025)
INNER_YEARS = 3          # inner chronological validation years per outer fold


# ----------------------------------------------------------------------------- data
def load_panel(zip_path=ZIP):
    """Download (once) and read the FAOSTAT Africa file; rebuild the Stage 2 modelling data exactly.
    Returns (raw_rows, data, train, test)."""
    zp = Path(zip_path)
    if not zp.is_file():
        with urlopen(URL, timeout=180) as r:
            zp.write_bytes(r.read())
    digest = hashlib.sha256(zp.read_bytes()).hexdigest()
    with zipfile.ZipFile(zp) as z, z.open("Production_Crops_Livestock_E_Africa.csv") as f:
        raw = pd.read_csv(f, encoding="utf-8", low_memory=False)
    feat = P.add_features(P.to_panel(raw))
    data = feat[(feat["Year"] >= P.MODEL_START) & feat[P.TARGET].notna()].reset_index(drop=True)
    data = data[~((data["Area_harvested_ha"] == 0) & (data[P.TARGET] > 0))].reset_index(drop=True)
    data = data[data["Yield_lag1"].notna()].reset_index(drop=True)          # Stage 2 Section 7
    train = data[data["Year"] < P.TEST_START].sort_values(["Year", "Area", "Item"]).reset_index(drop=True)
    test = data[data["Year"] >= P.TEST_START].sort_values(["Year", "Area", "Item"]).reset_index(drop=True)
    return {"raw_rows": len(raw), "digest": digest, "data": data, "train": train, "test": test}


def inner_splits(history, n=INNER_YEARS):
    """Chronological inner splits inside an outer training history: validate on each of its last n years,
    training on all earlier years. Returns [(train_idx, val_idx, val_year)] (positions within history)."""
    years = history["Year"].to_numpy()
    last = years.max()
    return [(np.where(years < v)[0], np.where(years == v)[0], int(v)) for v in range(last - n + 1, last + 1)]


# ----------------------------------------------------------------------------- estimator
class YieldRegressor(BaseEstimator, RegressorMixin):
    """Preprocessing + learner on a given list of input variables. Predictions are always in kg/ha.

    target = "level":      the learner predicts yield (kg/ha) directly.
    target = "log_change": the learner predicts log(yield_t / yield_{t-1}); the forecast is
                           yield_{t-1} * exp(prediction). Last year's yield is known at forecast time, so this
                           is a transformation of the target, not extra information.
    The preprocessor (median imputation, scaling, one-hot) is fitted inside fit(), on training rows only."""

    def __init__(self, estimator=None, columns=None, target="log_change"):
        self.estimator, self.columns, self.target = estimator, columns, target

    def _cols(self):
        return list(self.columns) if self.columns is not None else list(P.PREDICTORS)

    def fit(self, X, y):
        cols = self._cols()
        num = [c for c in cols if c in P.NUMERIC]
        cat = [c for c in cols if c in P.CATEGORICAL]
        self.pipe_ = Pipeline([("prep", P.make_preprocessor(num, cat)), ("model", clone(self.estimator))])
        y = np.asarray(y, float)
        if self.target == "log_change":
            y = np.log(np.clip(y, 1, None) / np.clip(X["Yield_lag1"].to_numpy(float), 1, None))
        self.pipe_.fit(X[cols], y)
        return self

    def predict(self, X):
        p = self.pipe_.predict(X[self._cols()])
        if self.target == "log_change":
            p = np.clip(X["Yield_lag1"].to_numpy(float), 1, None) * np.exp(np.clip(p, -5, 5))
        return np.clip(p, 0, None)

    def n_design_columns(self):
        return len(self.pipe_.named_steps["prep"].get_feature_names_out())


# ----------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred, p):
    """MAE and RMSE in kg/ha, R2 and adjusted R2 with p input variables."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2, "Adj_R2": 1 - (1 - r2) * (n - 1) / (n - p - 1)}


# ----------------------------------------------------------------------------- learners
ALGORITHMS = {"Ridge": "Ridge regression", "KNN": "k-nearest neighbours regression", "Tree": "Decision tree",
              "RF": "Random forest", "GB": "Gradient boosting (HistGradientBoosting)"}
FAMILY = {"Ridge": "Linear (L2-regularised)", "KNN": "Distance-based", "Tree": "Single tree",
          "RF": "Tree ensemble (bagging)", "GB": "Tree ensemble (boosting)", "Persistence": "Naive baseline"}
FIXED = {"Ridge": "closed-form solver", "KNN": "scaled numeric inputs, one-hot categories",
         "Tree": "random_state 42", "RF": "100 trees, bootstrap sample 50% of rows, random_state 42",
         "GB": "up to 500 rounds, early stopping (10% internal validation), random_state 42"}


def base_learner(name):
    return {"Ridge": Ridge(),
            "KNN": KNeighborsRegressor(),
            "Tree": DecisionTreeRegressor(random_state=SEED),
            "RF": RandomForestRegressor(n_estimators=100, max_samples=0.5, n_jobs=1, random_state=SEED),
            "GB": HistGradientBoostingRegressor(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                                n_iter_no_change=20, random_state=SEED)}[name]


TARGETS = ["level", "log_change"]
SPACES = {   # every learner gets the same budget: N_ITER random draws, each scored on the same inner years
    "Ridge": {"alpha": loguniform(1e-3, 1e3), "target": TARGETS},
    "KNN": {"n_neighbors": randint(3, 61), "weights": ["uniform", "distance"], "p": [1, 2], "target": TARGETS},
    "Tree": {"max_depth": [None, 6, 10, 15, 20], "min_samples_leaf": randint(5, 201),
             "max_features": [None, 0.5], "target": TARGETS},
    "RF": {"max_features": ["sqrt", 0.2, 0.33], "min_samples_leaf": randint(1, 31), "max_depth": [None, 12, 20],
           "target": TARGETS},
    "GB": {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(15, 64),
           "min_samples_leaf": randint(10, 201), "l2_regularization": loguniform(1e-3, 10), "target": TARGETS},
}


def make_model(name, params, columns):
    params = dict(params)
    target = params.pop("target")
    return YieldRegressor(clone(base_learner(name)).set_params(**params), columns=columns, target=target)


def _inner_score(name, params, history, tr, va, columns):
    m = make_model(name, params, columns).fit(history.iloc[tr], history[P.TARGET].iloc[tr])
    return mean_absolute_error(history[P.TARGET].iloc[va], m.predict(history.iloc[va]))


def nested_tune(name, history, columns_for_year, n_iter, seed, n_jobs=-1):
    """Random search on the chronological inner years of `history`.
    columns_for_year(v) gives the input variables selected for inner validation year v (or all).
    Primary metric: mean inner MAE (kg/ha), lower is better. Returns (best_params, best_inner_mae, seconds)."""
    t0 = time.perf_counter()
    cands = list(ParameterSampler(SPACES[name], n_iter=n_iter, random_state=seed))
    splits = inner_splits(history)
    scores = Parallel(n_jobs=n_jobs)(delayed(_inner_score)(name, c, history, tr, va, columns_for_year(v))
                                     for c in cands for tr, va, v in splits)
    scores = np.asarray(scores).reshape(len(cands), len(splits)).mean(axis=1)
    best = int(np.argmin(scores))
    return cands[best], float(scores[best]), time.perf_counter() - t0


def clean_params(p):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}
