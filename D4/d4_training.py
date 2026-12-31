"""D4 fold preparation and matched training. Run from D4 via the Stage 3 notebook."""
import hashlib
import json
import os
import platform
import sys
import threading
import time
import warnings
from contextlib import contextmanager
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

if __package__:
    from . import d4_pipeline as d4
else:
    import d4_pipeline as d4

RAW = Path("d4_stage2")
LOCAL = Path(".d4_runs")
OUT = Path("results/stage3")
FOLDS = [f"R{r}F{f}" for r in (1, 2) for f in range(1, 6)]
SEED = d4.SEED
INNER_TRAIN, INNER_VALID = 20000, 10000
CODES = np.arange(1, 8)
VARIANTS = {"A": (174, False), "B": (20, False), "C": (174, True), "D": (20, True)}


def save_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def measure(record):
    """Sample the current worker's resident memory, including shared input arrays."""
    process = psutil.Process()
    stop = threading.Event()
    peak = [process.memory_info().rss]

    def sample():
        while not stop.wait(0.05):
            peak[0] = max(peak[0], process.memory_info().rss)

    observer = threading.Thread(target=sample, daemon=True)
    observer.start()
    start = time.perf_counter()
    try:
        yield
    finally:
        record["seconds"] = time.perf_counter() - start
        stop.set()
        observer.join()
        record["peak_rss_mib"] = max(peak[0], process.memory_info().rss) / 2**20


def data_splits():
    X, y, ids = d4.load_data(RAW / d4.CLEAN.name)
    with np.load(RAW / "outer_split.npz") as file:
        dev, hold = file["train"], file["holdout"]
        np.testing.assert_array_equal(ids[dev], file["train_source_id"])
        np.testing.assert_array_equal(ids[hold], file["holdout_source_id"])
    expected_dev, expected_hold = d4.outer_split(y)
    np.testing.assert_array_equal(dev, expected_dev)
    np.testing.assert_array_equal(hold, expected_hold)
    with np.load(RAW / "fold_membership.npz") as file:
        np.testing.assert_array_equal(dev, file["train_positions"])
        np.testing.assert_array_equal(ids[dev], file["source_row_id"])
        membership = file["validation_fold"]
    splits = {}
    for i, (a, b) in enumerate(d4.make_cv().split(dev, y[dev])):
        rep, fold = divmod(i, 5)
        np.testing.assert_array_equal(b, np.flatnonzero(membership[rep] == fold + 1))
        assert not np.intersect1d(hold, dev[np.r_[a, b]]).size
        splits[FOLDS[i]] = dev[a], dev[b]
    return X, y, splits


def prepare(key, X, y, split, jobs):
    """Cache paired designs locally so all learners share exactly the same data."""
    folder = LOCAL / key
    folder.mkdir(parents=True, exist_ok=True)
    seed = SEED + FOLDS.index(key)
    train, valid = split
    inner_train, inner_valid = train_test_split(
        train, train_size=INNER_TRAIN, test_size=INNER_VALID,
        stratify=y[train], random_state=seed)
    assert not np.intersect1d(inner_train, inner_valid).size
    rows, names = [], {}
    for level, fit, val in [("inner", inner_train, inner_valid), ("outer", train, valid)]:
        prefix = folder / level
        row = dict(fold=key, level=level, operation="scale_select", seed=seed,
                   n_train=len(fit), n_valid=len(val))
        with measure(row):
            selector = d4.CropPreprocessor(n_jobs=jobs).fit(X[fit], y[fit])
            cols = selector.columns_
            names[level] = selector.get_feature_names_out().tolist()
            # Reuse the very same fitted scaler, retaining every column in this view.
            all_features = copy(selector)
            all_features.columns_ = np.arange(X.shape[1])
            z, v = all_features.transform(X[fit]), all_features.transform(X[val])
            short, short_v = np.ascontiguousarray(z[:, cols]), np.ascontiguousarray(v[:, cols])
            np.testing.assert_array_equal(short_v, selector.transform(X[val]))
        rows.append(row)
        np.save(str(prefix) + "_yv.npy", y[val])
        for width, xt, xv in [(174, z, v), (20, short, short_v)]:
            stem = f"{prefix}_{width}"
            np.save(stem + "_valid.npy", xv)
            record = dict(fold=key, level=level, operation=f"smote_{width}", seed=seed,
                          n_train=len(fit), n_valid=len(val))
            with measure(record):
                xx, yy = d4.smote_training(xt, y[fit], seed=seed, n_jobs=jobs)
                np.testing.assert_array_equal(yy[:len(fit)], y[fit])
                np.testing.assert_array_equal(xx[:len(fit)], xt)
                counts = np.bincount(yy)[1:]
                assert len(counts) == 7 and counts.min() == counts.max()
            rows.append(record)
            np.save(stem + "_X.npy", xx)
            np.save(stem + "_y.npy", yy)
            del xx, yy
        for kind, pos in [("training", fit), ("validation", val)]:
            freq = np.bincount(y[pos])[1:]
            for code, count in enumerate(freq, 1):
                rows.append(dict(fold=key, level=level, operation=kind, crop=d4.CROPS[code],
                                 observed=int(count), after_smote=int(freq.max() if kind == "training" else count)))
        del z, v, short, short_v, xt, xv
    save_json(folder / "prep.json", dict(records=rows, selected=names))
    print(key, "prepared", round(sum(r.get("seconds", 0) for r in rows), 1), "s", flush=True)


def prepare_group(keys, jobs):
    X, y, splits = data_splits()
    for key in keys:
        prepare(key, X, y, splits[key], jobs)


# Order also breaks exact inner-score ties. All learners get two trials.
GRID = {
    "LR": [{"C": 0.01}, {"C": 0.3}],
    "NB": [{"var_smoothing": 1e-9}, {"var_smoothing": 1e-3}],
    "DT": [{"max_depth": 12, "min_samples_leaf": 8},
           {"max_depth": 24, "min_samples_leaf": 2}],
    "RF": [{"max_depth": 14, "min_samples_leaf": 4},
           {"max_depth": 24, "min_samples_leaf": 1}],
    "GB": [{"max_leaf_nodes": 9, "learning_rate": 0.12},
           {"max_leaf_nodes": 19, "learning_rate": 0.15}],
}
LABELS = {"LR": "Multinomial logistic regression", "NB": "Gaussian Naive Bayes",
          "DT": "Decision tree", "RF": "Random Forest", "GB": "Histogram gradient boosting"}


def learner(code, trial, seed, jobs):
    params = GRID[code][trial]
    constructors = {
        "LR": lambda: LogisticRegression(solver="lbfgs", max_iter=400, tol=0.0003),
        "NB": GaussianNB,
        "DT": lambda: DecisionTreeClassifier(max_features="sqrt", random_state=seed),
        "RF": lambda: RandomForestClassifier(n_estimators=40, max_samples=0.12,
                                              random_state=seed, n_jobs=jobs),
        "GB": lambda: HistGradientBoostingClassifier(max_iter=32, max_bins=32,
                                                       max_features=0.3, early_stopping=False,
                                                       random_state=seed),
    }
    return constructors[code]().set_params(**params)


def matrices(key, level, variant, n_original):
    width, balanced = VARIANTS[variant]
    prefix = LOCAL / key / level
    stem = f"{prefix}_{width}"
    # The SMOTE arrays start with the untouched, original training rows.
    end = None if balanced else n_original
    x = np.load(stem + "_X.npy", mmap_mode="r")[:end]
    y = np.load(stem + "_y.npy", mmap_mode="r")[:end]
    xv = np.load(stem + "_valid.npy", mmap_mode="r")
    yv = np.load(str(prefix) + "_yv.npy")
    assert len(y) == len(x) and len(xv) == len(yv) and x.shape[1] == width
    return x, y, xv, yv


def fit_score(model, arrays, record):
    x, y, xv, yv = arrays
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = time.perf_counter()
        model.fit(x, y)
        record["fit_s"] = time.perf_counter() - start
    record["warnings"] = " | ".join(str(w.message).splitlines()[0] for w in caught)
    assert np.array_equal(model.classes_, CODES)
    if isinstance(model, RandomForestClassifier):
        model.n_jobs = 1  # Fixed reduction order for probability ties.
    start = time.perf_counter()
    probabilities = model.predict_proba(xv)
    record["predict_s"] = time.perf_counter() - start
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    record.update(n_fit=len(x), n_valid=len(yv), n_features=x.shape[1],
                  macro_f1=float(f1_score(yv, CODES[probabilities.argmax(1)], average="macro")))
    return probabilities


def explain(model, arrays, names, seed):
    """Permutation sensitivity on 1,400 training rows for the fold's leading eight inputs."""
    x, y = arrays[:2]
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), 200, replace=False) for c in CODES])
    xs, ys = x[idx].copy(), y[idx]
    order = rng.permutation(len(xs))
    blocks = [xs]
    for name in names[:8]:
        j = int(name[1:]) - 1 if x.shape[1] == 174 else names.index(name)
        block = xs.copy()
        block[:, j] = xs[order, j]
        blocks.append(block)
    pred = model.predict(np.vstack(blocks)).reshape(len(blocks), -1)
    scores = [f1_score(ys, p, average="macro") for p in pred]
    return {name: float(scores[0] - score) for name, score in zip(names, scores[1:])}


def train_one(key, variant, code, jobs):
    folder = LOCAL / key
    meta = json.loads((folder / "prep.json").read_text())
    n = {r["level"]: r["n_train"] for r in meta["records"] if r["operation"] == "scale_select"}
    seed = SEED + FOLDS.index(key)
    common = dict(fold=key, variant=variant, learner=code, seed=seed)
    tuning = []
    with threadpool_limits(limits=jobs, user_api="openmp"):
        inner = matrices(key, "inner", variant, n["inner"])
        for i, params in enumerate(GRID[code]):
            row = dict(common, trial=i, parameters=json.dumps(params, sort_keys=True))
            with measure(row):
                fit_score(learner(code, i, seed, jobs), inner, row)
            tuning.append(row)
        win = max(tuning, key=lambda r: r["macro_f1"])
        outer = matrices(key, "outer", variant, n["outer"])
        score = dict(common, trial=win["trial"], parameters=win["parameters"])
        with measure(score):
            model = learner(code, win["trial"], seed, jobs)
            prob = fit_score(model, outer, score)
            effect = explain(model, outer, meta["selected"]["outer"], seed)
        stem = folder / f"{variant}_{code}"
        np.save(stem.with_suffix(".npy"), prob)
        save_json(stem.with_suffix(".json"), dict(tuning=tuning, score=score, effect=effect))
        print(key, variant, code, round(score["macro_f1"], 5),
              round(score["seconds"], 2), score["warnings"], flush=True)


def train_group(keys, variants, jobs):
    for key in keys:
        for variant in variants:
            for code in GRID:
                train_one(key, variant, code, jobs)


def environment():
    return dict(python=sys.version.split()[0], platform=platform.platform(),
                logical_cpus=os.cpu_count(), ram_gib=round(psutil.virtual_memory().total / 2**30, 2),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                scikit_learn=sklearn.__version__, psutil=psutil.__version__)


def fingerprint():
    """Do not reuse prior experiments after code, data or environment changes."""
    h = hashlib.sha256()
    for path in (Path(__file__), Path(d4.__file__), RAW / d4.CLEAN.name,
                 RAW / "outer_split.npz", RAW / "fold_membership.npz"):
        with path.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
    h.update(json.dumps(environment(), sort_keys=True).encode())
    return h.hexdigest()


def run_experiment(resume=True, prep_jobs=8, fit_jobs=4):
    """Rebuild incomplete folds. Keep the verified Stage 2 files read-only."""
    LOCAL.mkdir(exist_ok=True)
    X, y, splits = data_splits()
    signature = fingerprint()
    for key in FOLDS:
        folder = LOCAL / key
        marker = folder / "complete.json"
        cached = json.loads(marker.read_text()) if marker.exists() else {}
        if (resume and cached.get("signature") == signature and
                cached.get("prep_jobs") == prep_jobs and cached.get("fit_jobs") == fit_jobs):
            print(key, "using completed fold")
            continue
        marker.unlink(missing_ok=True)
        prepare(key, X, y, splits[key], prep_jobs)
        train_group([key], VARIANTS, fit_jobs)
        save_json(marker, dict(signature=signature, prep_jobs=prep_jobs, fit_jobs=fit_jobs))
    return collect()


def collect():
    """Cross-check split sizes, selection, tuning and scores before exporting aggregates."""
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, splits = data_splits()
    del X
    selection = pd.read_csv(RAW / "D4_Fold_Features.csv")
    config, tuning, scores, effects, columns, timing, counts = [], [], [], [], [], [], []
    for variant, (width, balanced) in VARIANTS.items():
        for code, grid in GRID.items():
            fixed = learner(code, 0, SEED, 4).get_params()
            fixed = {k: v for k, v in fixed.items() if k not in grid[0]
                     and k not in ("random_state", "n_jobs")}
            config.append(dict(variant=variant, learner=code, model=LABELS[code],
                               n_features=width, smote=balanced, grid=json.dumps(grid, sort_keys=True),
                               fixed=json.dumps(fixed, sort_keys=True)))
    for key in FOLDS:
        folder = LOCAL / key
        meta = json.loads((folder / "prep.json").read_text())
        ref = selection.loc[selection.split == key].sort_values("rank").ID.tolist()
        assert meta["selected"]["outer"] == ref, f"{key} differs from Stage 2"
        for level, names in meta["selected"].items():
            assert len(set(names)) == 20 and set(names).issubset(d4.PREDICTORS)
            columns.extend(dict(fold=key, level=level, rank=i, feature=f)
                           for i, f in enumerate(names, 1))
        for record in meta["records"]:
            (counts if "crop" in record else timing).append(record)
        tr, va = splits[key]
        yv = np.load(folder / "outer_yv.npy")
        np.testing.assert_array_equal(yv, y[va])
        for variant, (width, balanced) in VARIANTS.items():
            for code in GRID:
                stem = folder / f"{variant}_{code}"
                result = json.loads(stem.with_suffix(".json").read_text())
                row, trials = result["score"], result["tuning"]
                assert [r["trial"] for r in trials] == [0, 1]
                assert all(r["n_valid"] == INNER_VALID for r in trials)
                assert all(r["fold"] == key and r["learner"] == code and
                           r["variant"] == variant and r["n_features"] == width and
                           json.loads(r["parameters"]) == GRID[code][r["trial"]]
                           for r in trials + [row])
                assert row["trial"] == max(trials, key=lambda r: r["macro_f1"])["trial"]
                assert row["n_valid"] == len(va)
                assert row["n_fit"] == (7 * np.bincount(y[tr]).max() if balanced else len(tr))
                probs = np.load(stem.with_suffix(".npy"))
                assert probs.shape == (len(va), 7) and np.isfinite(probs).all()
                np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
                check = f1_score(yv, CODES[probs.argmax(axis=1)], average="macro")
                np.testing.assert_allclose(row["macro_f1"], check, rtol=0, atol=1e-12)
                scores.append(row)
                tuning.extend(trials)
                effects.extend(dict(fold=key, variant=variant, learner=code, feature=f, drop=drop)
                               for f, drop in result["effect"].items())
    tables = {"configurations": config, "tuning": tuning, "fold_scores": scores,
              "selected_inputs": columns, "preprocessing": timing, "class_counts": counts,
              "feature_effects": effects}
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    dictionary = pd.read_csv(RAW / "predictor_dictionary.csv")
    assert dictionary.ID.tolist() == list(d4.PREDICTORS)
    frames["feature_dictionary"] = dictionary[["ID", "Sensor", "Date", "Measurement"]]
    for name, frame in frames.items():
        frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
    return frames
