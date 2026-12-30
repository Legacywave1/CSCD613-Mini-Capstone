"""Reusable preprocessing for UCI crop mapping (DOI 10.24432/C5G89D).

The data loader returns unscaled predictors in f1...f174 order. Fit a fresh
pipeline inside each training fold. See README.md for a complete example.
"""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

SEED = 42
CHUNK = 20_000
TARGET = "label"
PREDICTORS = tuple(f"f{i}" for i in range(1, 175))
CROPS = {1: "Corn", 2: "Peas", 3: "Canola", 4: "Soybeans",
         5: "Oats", 6: "Wheat", 7: "Broadleaf"}
ARCHIVE = "crop+mapping+using+fused+optical+radar+data+set.zip"
URL = "https://archive.ics.uci.edu/static/public/525/" + ARCHIVE
SHA256 = "6068727400df7cc12b397d572c9293220cba2515aed6d7573f40cf009a571c3a"
CLEAN = Path("d4_stage2/crop_clean_174.npz")


def _check_archive(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Unexpected UCI archive checksum. Check the download.")


def _read_archive(path):
    """Apply the notebook's fixed quality checks before any learned steps."""
    _check_archive(path)
    X = np.empty((325_834, len(PREDICTORS)), dtype=np.float64)
    y = np.empty(len(X), dtype=np.int8)
    keys = np.empty(len(X), dtype=np.uint64)
    start = 0
    with ZipFile(path) as archive, archive.open("WinnipegDataset.txt") as source:
        for frame in pd.read_csv(source, chunksize=CHUNK, dtype=np.float64):
            if list(frame.columns) != [TARGET, *PREDICTORS]:
                raise ValueError("Unexpected source columns")
            if not np.isfinite(frame.to_numpy()).all() or not frame[TARGET].isin(CROPS).all():
                raise ValueError("Missing or non-finite value, or unknown crop code")
            for red, nir, ndvi in [("f101", "f103", "f104"), ("f139", "f141", "f142")]:
                r, n, v = frame[red], frame[nir], frame[ndvi]
                valid = (r > 0) & (n > 0) & v.between(-1, 1)
                if not (valid & ((v - (n-r)/(n+r)).abs() <= 1e-4)).all():
                    raise ValueError(f"Invalid {ndvi} measurement")
            # Retain extreme EVI values. Their review flags are in the notebook.
            stop = start + len(frame)
            X[start:stop] = frame.iloc[:, 1:]
            y[start:stop] = frame[TARGET]
            block = X[start:stop]
            block[block == 0] = 0.0  # Canonicalise signed zeros before hashing.
            keys[start:stop] = pd.util.hash_pandas_object(pd.DataFrame(block), index=False)
            start = stop
    if start != len(X):
        raise ValueError(f"Expected {len(X)} observations, read {start}")

    # Only hash matches need full row comparisons. Keep one exact duplicate
    # and exclude every copy of a predictor vector with conflicting labels.
    idx = np.flatnonzero(pd.Series(keys).duplicated(keep=False))
    candidates = pd.DataFrame(X[idx], columns=PREDICTORS, index=idx)
    candidates[TARGET] = y[idx]
    repeated = candidates.duplicated()
    unique = candidates.loc[~repeated]
    conflicts = unique.duplicated(subset=list(PREDICTORS), keep=False)
    keep = np.ones(len(X), dtype=bool)
    keep[candidates.index[repeated]] = False
    keep[unique.index[conflicts]] = False
    return X[keep], y[keep], np.flatnonzero(keep)


def load_data(path=None):
    """Return (X, y, source_row_id) from the notebook export or the UCI ZIP.

    By default prefer the local cleaned archive, then a local UCI ZIP.
    If neither exists, verify a temporary download. An explicit path is
    always local. No downloaded or processed data is committed to Git.
    """
    if path is None:
        path = CLEAN if CLEAN.is_file() else Path(ARCHIVE)
        if not path.exists():
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / ARCHIVE
                with urlopen(URL, timeout=180) as source, local.open("wb") as dest:
                    shutil.copyfileobj(source, dest, length=1024**2)
                return load_data(local)
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            required = {"X", TARGET, "feature_ids", "source_row_id"}
            if not required.issubset(data.files) or data["feature_ids"].tolist() != list(PREDICTORS):
                raise ValueError("Use crop_clean_174.npz with unscaled f1 through f174")
            X, y, ids = data["X"], data[TARGET], data["source_row_id"]
    else:
        X, y, ids = _read_archive(path)
    if (X.shape != (325_770, len(PREDICTORS)) or y.shape != (len(X),)
            or ids.shape != y.shape or not np.issubdtype(ids.dtype, np.integer)
            or not np.all(ids[1:] > ids[:-1]) or ids[0] < 0 or ids[-1] >= 325_834
            or not np.isfinite(X).all() or not np.array_equal(np.unique(y), list(CROPS))):
        raise ValueError("Invalid D4 matrix, labels or original row positions")
    return X, y, ids


def outer_split(y):
    """Return training and preliminary holdout indices into the cleaned arrays."""
    return train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED)


def make_cv():
    """Use with the development rows returned by outer_split, in their original split order."""
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)


def _rank_features(Z, y, n_jobs, seed):
    f = np.empty(Z.shape[1])
    for start in range(0, len(f), 16):
        cols = slice(start, start + 16)
        f[cols] = f_classif(Z[:, cols].astype(np.float64), y)[0]
    forest = RandomForestClassifier(
        n_estimators=96, max_depth=18, min_samples_leaf=2, max_features="sqrt",
        bootstrap=True, max_samples=0.25, class_weight="balanced",
        random_state=seed, n_jobs=n_jobs,
    ).fit(Z, y)
    f_rank = pd.Series(f).rank(ascending=False).to_numpy()
    rf_rank = pd.Series(forest.feature_importances_).rank(ascending=False).to_numpy()
    if not np.isfinite(f_rank).all():
        raise ValueError("Undefined ANOVA ranks. Check variation within the training fold.")
    return f_rank, rf_rank


class CropPreprocessor(TransformerMixin, BaseEstimator):
    """Training-only standardisation and optional Stage 2 feature selection.

    select="combined" ranks by mean ANOVA and forest rank, breaking ties
    by forest rank and original column number. select=None keeps all columns.
    """

    def __init__(self, select="combined", k=20, threshold=0.95, n_jobs=1, random_state=SEED):
        self.select = select
        self.k = k
        self.threshold = threshold
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.select not in ("combined", None):
            raise ValueError("select must be 'combined' or None")
        if hasattr(X, "columns") and tuple(X.columns) != PREDICTORS:
            raise ValueError("Provide only f1 through f174, in order")
        X = validate_data(self, X, dtype=np.float64)
        if X.shape[1] != len(PREDICTORS):
            raise ValueError("Expected 174 unscaled predictors")
        scaler = StandardScaler()
        for start in range(0, len(X), CHUNK):
            scaler.partial_fit(X[start:start + CHUNK])
        columns = np.arange(X.shape[1])
        if self.select is not None:
            if not isinstance(self.k, (int, np.integer)) or not 1 <= self.k <= X.shape[1]:
                raise ValueError("k must be between 1 and 174")
            if not 0 < self.threshold <= 1:
                raise ValueError("threshold must be in (0, 1]")
            y = np.asarray(y)
            if y.shape != (len(X),) or np.unique(y).size < 2:
                raise ValueError("Selection requires aligned labels for at least two classes")
            if np.any(scaler.var_ == 0):
                raise ValueError("Constant predictor in training fold")
            Z = np.empty(X.shape, dtype=np.float32)
            cross = np.zeros((X.shape[1], X.shape[1]))
            for start in range(0, len(X), CHUNK):
                block = slice(start, start + CHUNK)
                z = scaler.transform(X[block])
                cross += z.T @ z
                Z[block] = z
            norm = np.sqrt(cross.diagonal())
            corr = cross / np.outer(norm, norm)
            fr, rr = _rank_features(Z, y, self.n_jobs, self.random_state)
            chosen = []
            for j in np.lexsort((columns, rr, (fr + rr) / 2)):
                if not chosen or np.abs(corr[j, chosen]).max() < self.threshold:
                    chosen.append(j)
                if len(chosen) == self.k:
                    break
            if len(chosen) < self.k:
                raise ValueError(f"Only {len(chosen)} predictors passed the correlation filter")
            columns = np.asarray(chosen)
        self.scaler_ = scaler
        self.columns_ = columns
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        if hasattr(X, "columns") and tuple(X.columns) != PREDICTORS:
            raise ValueError("Provide only f1 through f174, in order")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        cols = self.columns_
        output = np.empty((len(X), len(cols)), dtype=np.float32)
        for start in range(0, len(X), CHUNK):
            block = slice(start, start + CHUNK)
            output[block] = (X[block, cols] - self.scaler_.mean_[cols]) / self.scaler_.scale_[cols]
        return output

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "columns_")
        if input_features is not None and tuple(input_features) != PREDICTORS:
            raise ValueError("Input feature names must follow f1 through f174")
        return np.asarray(PREDICTORS)[self.columns_]


def make_model_pipeline(classifier, select="combined", **selector_args):
    """Build an unfitted scikit-learn pipeline for one classifier or a CV search."""
    return Pipeline([
        ("pre", CropPreprocessor(select=select, **selector_args)),
        ("clf", clone(classifier)),
    ])


def smote_training(X, y, seed=SEED, k=5, n_jobs=1):
    """Match Stage 2 SMOTE on transformed training data only, after selection."""
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
    if X.ndim != 2 or not len(X) or y.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError("Expected a finite training matrix with aligned labels")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    samples, targets = [X], [y]
    for code, count in zip(classes, counts):
        gap = int(counts.max() - count)
        if not gap:
            continue
        if count <= k:
            raise ValueError(f"Class {code} needs at least {k+1} examples for SMOTE")
        points = X[y == code]
        anchors = rng.integers(count, size=gap)
        unique, inverse = np.unique(anchors, return_inverse=True)
        nn = cKDTree(points).query(points[unique], k=k+1, workers=n_jobs)[1]
        # Exclude the anchor even when several records share a distance of zero.
        order = np.argsort(nn == unique[:, None], axis=1, kind="stable")
        pool = np.take_along_axis(nn, order[:, :k], axis=1)
        other = pool[inverse.ravel(), rng.integers(k, size=gap)]
        fraction = rng.random((gap, 1)).astype(np.float32)
        samples.append(points[anchors] + fraction * (points[other] - points[anchors]))
        targets.append(np.full(gap, code, dtype=y.dtype))
    return np.vstack(samples), np.concatenate(targets)
