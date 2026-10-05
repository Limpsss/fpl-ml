# %% [markdown]
# # Minutes model: training-window, recency-weight and `starts` experiments
#
# Run cell by cell (VS Code / Jupytext / paste into a notebook).
#
# Rules that keep results comparable:
#   * Every experiment uses the SAME validation seasons (VALID_SEASONS).
#   * 2025 (the final test season) is never used here.
#   * One thing changes per experiment; the model params stay fixed.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv("../data/features/features_master.csv")
TARGET = "minutes"

BASE_FEATURES = [
    "was_home",
    "position_id",
    "rolling_fixture_count_3",
    "rolling_fixture_count_5",
    "rolling_minutes_per_fixture_3",
    "rolling_minutes_per_fixture_5",
    "rolling_appearances_per_fixture_3",
    "rolling_appearances_per_fixture_5",
]
RF_PARAMS = dict(
    n_estimators=200, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=-1
)

# Fixed folds for every experiment. 2025 stays untouched as the final test.
VALID_SEASONS = [2021, 2022, 2023, 2024]


# %% [markdown]
# ## Helpers

# %%
def score(y_true, preds) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, preds))),
    }


def run_cv(
    df,
    feature_cols,
    *,
    min_train_season=None,   # only train on seasons >= this
    window=None,             # only train on the last `window` seasons before the fold
    decay=None,              # sample weight = decay ** (seasons_ago); None = unweighted
    require_non_null=None,   # drop training rows where these columns are NaN
    name="run",
):
    """Expanding/sliding-window CV over VALID_SEASONS. Returns one row per fold."""
    rows = []
    for valid_season in VALID_SEASONS:
        train = df[df["season_start"] < valid_season]
        valid = df[df["season_start"] == valid_season]

        if min_train_season is not None:
            train = train[train["season_start"] >= min_train_season]
        if window is not None:
            train = train[train["season_start"] >= valid_season - window]
        if require_non_null:
            train = train.dropna(subset=require_non_null)
        if train.empty:
            continue

        weights = None
        if decay is not None:
            weights = decay ** (valid_season - train["season_start"]).to_numpy()

        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(train[feature_cols], train[TARGET], sample_weight=weights)
        preds = model.predict(valid[feature_cols])

        rows.append(
            {
                "experiment": name,
                "valid_season": valid_season,
                "n_train": len(train),
                **score(valid[TARGET], preds),
            }
        )
    return pd.DataFrame(rows)


def baseline_cv(df, column="rolling_minutes_per_fixture_5", name="baseline: rolling_5"):
    rows = []
    for valid_season in VALID_SEASONS:
        valid = df[df["season_start"] == valid_season]
        rows.append(
            {
                "experiment": name,
                "valid_season": valid_season,
                "n_train": 0,
                **score(valid[TARGET], valid[column]),
            }
        )
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean/std across folds, best (lowest RMSE) first."""
    return (
        results.groupby("experiment")[["mae", "rmse"]]
        .agg(["mean", "std"])
        .sort_values(("rmse", "mean"))
        .round(3)
    )


all_results = []


# %% [markdown]
# ## 0. Baselines on exactly these folds

# %%
all_results.append(baseline_cv(df))
all_results.append(
    baseline_cv(df, "rolling_minutes_per_fixture_3", "baseline: rolling_3")
)
summarise(pd.concat(all_results))


# %% [markdown]
# ## A. How much history? (features fixed = BASE_FEATURES)

# %%
all_results += [
    run_cv(df, BASE_FEATURES, name="A: all seasons"),
    run_cv(df, BASE_FEATURES, window=3, name="A: last 3 seasons"),
    run_cv(df, BASE_FEATURES, window=2, name="A: last 2 seasons"),
    run_cv(df, BASE_FEATURES, min_train_season=2019, name="A: from 2019"),
]
summarise(pd.concat(all_results))


# %% [markdown]
# Per-fold view: does the ranking hold in every season, or only on average?

# %%
res = pd.concat(all_results)
res.pivot(index="experiment", columns="valid_season", values="rmse").round(2)


# %% [markdown]
# ## B. Recency weighting (keep all seasons, down-weight old ones)

# %%
all_results += [
    run_cv(df, BASE_FEATURES, decay=0.85, name="B: decay 0.85"),
    run_cv(df, BASE_FEATURES, decay=0.7, name="B: decay 0.7"),
    run_cv(df, BASE_FEATURES, decay=0.5, name="B: decay 0.5"),
]
summarise(pd.concat(all_results))


# %% [markdown]
# ## C. The `starts` column
#
# First: where is it missing?

# %%
null_by_season = (
    df.groupby("season_start")[["starts", "expected_goals", "expected_assists"]]
    .apply(lambda g: g.isna().mean())
    .round(3)
)
null_by_season


# %% [markdown]
# `starts` rolling features, built the same way as `features.py`:
# aggregate to player-gameweek (handles double gameweeks), shift(1) so the
# current gameweek is excluded, then rolling sums joined back to fixture rows.
#
# Seasons with no `starts` data stay NaN (not 0): `min_count=1` keeps an
# all-NaN gameweek as NaN, and the denominator only counts fixtures where
# `starts` was actually recorded.

# %%
def add_rolling_starts(df: pd.DataFrame, windows=(3, 5)) -> pd.DataFrame:
    keys = ["stable_player_id", "season", "gameweek"]
    df = df.copy()
    df = df.drop(
        columns=[c for c in df.columns if c.startswith("rolling_starts_")],
        errors="ignore",
    )
    df["_start_known"] = df["starts"].notna().astype(int)

    pgw = (
        df.groupby(keys, as_index=False, sort=False)
        .agg(
            season_start=("season_start", "first"),
            gw_starts=("starts", lambda s: s.sum(min_count=1)),
            gw_start_fixtures=("_start_known", "sum"),
        )
        .sort_values(["stable_player_id", "season_start", "gameweek"])
        .reset_index(drop=True)
    )

    def rolling_sum(col, window):
        return pgw.groupby("stable_player_id", sort=False)[col].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).sum()
        )

    for w in windows:
        starts = rolling_sum("gw_starts", w)
        known = rolling_sum("gw_start_fixtures", w)
        pgw[f"rolling_starts_per_fixture_{w}"] = starts / known.where(known > 0)

    cols = [c for c in pgw.columns if c.startswith("rolling_starts_")]
    out = df.merge(
        pgw[keys + cols], on=keys, how="left", validate="many_to_one", sort=False
    )
    return out.drop(columns="_start_known")


df = add_rolling_starts(df)
START_FEATURES = BASE_FEATURES + [
    "rolling_starts_per_fixture_3",
    "rolling_starts_per_fixture_5",
]
df.groupby("season_start")[["rolling_starts_per_fixture_5"]].agg(
    lambda s: s.isna().mean()
).round(3)


# %% [markdown]
# Fair comparison: both rows train ONLY on seasons where `starts` exists, and
# validate on the same folds. The only difference is the starts features.

# %%
first_starts_season = int(df.loc[df["starts"].notna(), "season_start"].min())
print("First season with starts data:", first_starts_season)

# Folds must have starts history available, so restrict to the later folds.
FOLDS_WITH_STARTS = [s for s in VALID_SEASONS if s > first_starts_season]
saved_folds = VALID_SEASONS
VALID_SEASONS = FOLDS_WITH_STARTS

c_results = [
    baseline_cv(df, name="C-baseline: rolling_5"),
    run_cv(
        df,
        BASE_FEATURES,
        min_train_season=first_starts_season,
        name="C: no starts features",
    ),
    run_cv(
        df,
        START_FEATURES,
        min_train_season=first_starts_season,
        name="C: with starts features",
    ),
    run_cv(df, BASE_FEATURES, name="C: no starts, ALL seasons"),
]
VALID_SEASONS = saved_folds
summarise(pd.concat(c_results))


# %% [markdown]
# ## Reading the results
#
# * Compare mean AND std of RMSE/MAE across folds; a gain smaller than the
#   fold-to-fold std is noise. Check the per-fold pivot to see if the ranking
#   is consistent.
# * RMSE is the metric to optimise (expected points needs the conditional
#   mean); MAE is reported because the rolling baseline tends to do well there.
# * Record the winning window/weights/features in an `ExperimentResult`
#   (log the CV mean and std plus the baseline numbers).
