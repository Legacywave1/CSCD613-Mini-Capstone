"""Shared D1 preprocessing: FAOSTAT QCL crop-yield panel (Africa)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "Yield_kg_ha"
FIRST_YEAR, MODEL_START, LAST_YEAR = 2000, 2005, 2024
TEST_START = 2022                      # hold-out test years: 2022-2024
VAL_YEARS = list(range(2012, 2022))  # forward-chaining validation years

NUMERIC = ["Yield_lag1", "Yield_trend", "Yield_roll3_std", "log_Area_lag1", "Area_growth", "Year"]
CATEGORICAL = ["Area", "Item"]
PREDICTORS = NUMERIC + CATEGORICAL
# feature set of the first draft, kept only to show the collinearity problem
DRAFT_NUMERIC = ["Yield_lag1", "Yield_lag2", "Yield_roll3_mean", "Yield_roll3_std",
                 "Area_lag1", "Production_lag1", "Year", "Year_sin"]
SAME_YEAR_LEAKS = ["Production_t", "Area_harvested_ha"]
ELEMENTS = {"Yield": ("Yield_kg_ha", "kg/ha"), "Area harvested": ("Area_harvested_ha", "ha"),
            "Production": ("Production_t", "t")}


def to_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """Wide FAOSTAT bulk file -> one row per country x crop x year (countries and single crops only)."""
    d = raw[(raw["Area Code"] < 5000) & (raw["Item Code"] < 1000)]          # drop regions and aggregate items
    d = d[d["Element"].isin(ELEMENTS)]
    d = d[d["Unit"] == d["Element"].map(lambda e: ELEMENTS[e][1])]          # crops only: kg/ha, ha, t
    years = [f"Y{y}" for y in range(FIRST_YEAR, LAST_YEAR + 1)]
    long = d.melt(id_vars=["Area", "Item", "Element"], value_vars=years, var_name="Year", value_name="Value")
    long["Year"] = long["Year"].str[1:].astype(int)
    flags = d.melt(id_vars=["Area", "Item", "Element"], value_vars=[y + "F" for y in years],
                   var_name="Year", value_name="Flag")
    flags["Year"] = flags["Year"].str[1:5].astype(int)
    panel = long.pivot_table(index=["Area", "Item", "Year"], columns="Element", values="Value").reset_index()
    panel.columns.name = None
    panel = panel.rename(columns={k: v[0] for k, v in ELEMENTS.items()})
    yflag = flags[flags["Element"] == "Yield"].drop(columns="Element").rename(columns={"Flag": "Yield_flag"})
    return panel.merge(yflag, on=["Area", "Item", "Year"], how="left")


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    """History features from earlier years only, on a complete year grid so shift(1) = previous calendar year."""
    series = panel[["Area", "Item"]].drop_duplicates()
    grid = series.merge(pd.DataFrame({"Year": range(FIRST_YEAR, LAST_YEAR + 1)}), how="cross")
    p = grid.merge(panel, on=["Area", "Item", "Year"], how="left").sort_values(["Area", "Item", "Year"])
    g = p.groupby(["Area", "Item"], sort=False)
    y, a = g[TARGET], g["Area_harvested_ha"]
    p["Yield_lag1"] = y.shift(1)
    p["Yield_lag2"] = y.shift(2)
    p["Yield_trend"] = p["Yield_lag1"] - p["Yield_lag2"]
    p["Yield_roll3_mean"] = y.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    p["Yield_roll3_std"] = y.transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
    p["Area_lag1"] = a.shift(1)
    p["Production_lag1"] = g["Production_t"].shift(1)
    p["log_Area_lag1"] = np.log1p(p["Area_lag1"])
    p["Area_growth"] = p["log_Area_lag1"] - np.log1p(a.shift(2))
    p["Year_sin"] = np.sin(2 * np.pi * (p["Year"] % 10) / 10)
    return p.reset_index(drop=True)


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), list(numeric)))
    if categorical:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      list(categorical)))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def forward_folds(years: pd.Series, val_years=VAL_YEARS):
    """Expanding-window folds: train on all years before Y, validate on year Y."""
    years = np.asarray(years)
    return [(np.where(years < v)[0], np.where(years == v)[0]) for v in val_years]


def vif(X: pd.DataFrame) -> pd.Series:
    """VIF_j = 1 / (1 - R^2_j), R^2_j from regressing column j on all other columns (with intercept)."""
    X = X.dropna()
    out = {}
    for c in X.columns:
        others = X.drop(columns=c)
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        out[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out)

def select_features(history):
    # Only the supplied history is available. Reserve its last year for permutation.
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import mean_absolute_error
    inner_year = history.Year.max()
    fit = history[history.Year < inner_year]
    check = history[history.Year == inner_year]
    assert len(fit) and len(check) and inner_year < TEST_START
    y = fit[TARGET]
    association = fit[NUMERIC].corrwith(y).abs()
    for name in CATEGORICAL:
        association[name] = np.sqrt(y.groupby(fit[name]).transform('mean').var() / y.var())
    model = Pipeline([('prep', make_preprocessor()),
                      ('rf', RandomForestRegressor(n_estimators=40, min_samples_leaf=3,
                              max_features=0.5, random_state=SEED, n_jobs=4))])
    model.fit(fit[PREDICTORS], y)
    X, actual = check[PREDICTORS], check[TARGET]
    base = mean_absolute_error(actual, model.predict(X))
    importance = permutation_importance(model, X, actual, scoring='neg_mean_absolute_error',
                                        n_repeats=5, random_state=SEED)
    table = pd.DataFrame({'association': association.reindex(PREDICTORS),
                          'relative_mae_increase': importance.importances_mean / base})
    table['filter_pass'] = table.association >= 0.10
    table['permutation_pass'] = table.relative_mae_increase >= 0.01
    table['selected'] = table.filter_pass | table.permutation_pass
    return table.rename_axis('feature')
