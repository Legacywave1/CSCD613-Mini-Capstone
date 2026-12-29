"""D2 (MEPS 2022) reusable preprocessing: cleaning, column transformer and target binning.
Every function that learns from data must be fitted on training data only."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

SEED = 42
TARGET = "TOTEXP22"
ID = "DUPERSID"
NUMERIC = ["AGE22X", "EDUCYR", "FAMINC22"]                   # continuous
ORDINAL = ["POVCAT22", "RTHLTH53", "MNHLTH53"]               # ordered 1-5 scales
NOMINAL = ["SEX", "RACETHX", "REGION22", "MARRY22X", "INSCOV22", "EMPST53"]
BINARY = ["HIBPDX", "CHDDX", "STRKDX", "EMPHDX", "ARTHDX", "ASTHDX", "CANCERDX", "DIABDX_M18"]
PREDICTORS = NUMERIC + ORDINAL + NOMINAL + BINARY
CLASS_NAMES = ["Low", "Medium", "High"]
# MEPS reserved codes: -1 inapplicable, -7 refused, -8 don't know, -15 cannot be computed.
RESERVED = [-1, -7, -8, -15]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Adults only, reserved survey codes -> NaN, yes/no flags 1/2 -> 1/0.
    FAMINC22 is excluded from the code replacement: negative family income (business losses) is valid."""
    df = raw.loc[raw["AGE22X"] >= 18].copy()
    for col in PREDICTORS:
        if col != "FAMINC22":
            df[col] = df[col].where(~df[col].isin(RESERVED))
    for col in BINARY:
        df[col] = df[col].map({1: 1, 2: 0})
    return df.reset_index(drop=True)


def make_preprocessor(numeric=None, ordinal=None, nominal=None, binary=None):
    """Impute -> transform -> scale/encode. Pass subsets to build the selected-feature workflow."""
    numeric = NUMERIC if numeric is None else numeric
    ordinal = ORDINAL if ordinal is None else ordinal
    nominal = NOMINAL if nominal is None else nominal
    binary = BINARY if binary is None else binary
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("yeojohnson", PowerTransformer(method="yeo-johnson"))]), numeric))
    if ordinal:
        parts.append(("ord", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("scale", StandardScaler())]), ordinal))
    if nominal:
        parts.append(("nom", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), nominal))
    if binary:
        parts.append(("bin", SimpleImputer(strategy="most_frequent"), binary))
    return ColumnTransformer(parts, verbose_feature_names_out=True)


def split_by_group(names, predictors=PREDICTORS):
    """Return the original variable for each transformed column name (e.g. nom__RACETHX_2.0 -> RACETHX)."""
    out = []
    for n in names:
        base = n.split("__", 1)[1]
        out.append(next(p for p in sorted(predictors, key=len, reverse=True)
                        if base == p or base.startswith(p + "_")))
    return out


def fit_bins(y_train, method):
    """Learn two cut points (US$) from TRAINING targets only."""
    y_train = np.asarray(y_train, dtype=float)
    if method == "equal_frequency":
        return np.quantile(y_train, [1 / 3, 2 / 3])
    if method == "log_kmeans":
        z = np.log1p(y_train).reshape(-1, 1)
        centres = np.sort(KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(z).cluster_centers_.ravel())
        return np.expm1((centres[:-1] + centres[1:]) / 2)   # midpoints between ordered centres
    raise ValueError(method)


def apply_bins(y, edges):
    """0 = Low, 1 = Medium, 2 = High. A value equal to an edge goes to the lower class."""
    return np.digitize(np.asarray(y, dtype=float), edges, right=True)
