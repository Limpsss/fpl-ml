from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Each fold trains on every season before the validation season.
# The test season (2025) is never part of CV.
VALID_SEASONS = [2021, 2022, 2023, 2024]


def regression_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
    }


def season_folds(df: pd.DataFrame, valid_seasons: list[int] = VALID_SEASONS):
    """Yield (valid_season, train_df, valid_df) with an expanding training window."""
    for valid_season in valid_seasons:
        train = df[df["season_start"] < valid_season]
        valid = df[df["season_start"] == valid_season]
        if train.empty or valid.empty:
            raise ValueError(f"Fold {valid_season} has no training or validation rows")
        yield valid_season, train, valid


def cross_validate(
    df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    make_model: Callable[[], object],
    clip: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Fit a fresh model per season fold. Returns one row of metrics per fold."""
    rows = []
    for valid_season, train, valid in season_folds(df):
        model = make_model().fit(train[feature_cols], train[target])
        predictions = model.predict(valid[feature_cols])
        if clip is not None:
            predictions = np.clip(predictions, *clip)
        rows.append({"valid_season": valid_season, **regression_metrics(valid[target], predictions)})
    return pd.DataFrame(rows)


def baseline_cv(df: pd.DataFrame, column: str, target: str) -> pd.DataFrame:
    """Use an existing column as the prediction, scored on the same folds."""
    rows = [
        {"valid_season": valid_season, **regression_metrics(valid[target], valid[column])}
        for valid_season, _, valid in season_folds(df)
    ]
    return pd.DataFrame(rows)


def score_folds(
    df: pd.DataFrame,
    target: str,
    predict_fold: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    metrics: Callable[[pd.Series, np.ndarray], dict[str, float]],
) -> pd.DataFrame:
    """Score any predictor on the season folds. Returns one row of metrics per fold.

    predict_fold(train, valid) returns the predictions for `valid` (values, class
    probabilities, ...), so models and baselines are scored the same way.
    """
    rows = []
    for valid_season, train, valid in season_folds(df):
        rows.append({"valid_season": valid_season, **metrics(valid[target], predict_fold(train, valid))})
    return pd.DataFrame(rows)


def summarise_cv(folds: pd.DataFrame, primary: str = "rmse") -> dict[str, object]:
    """Mean and std of every metric across folds, plus the per-fold `primary` metric."""
    summary: dict[str, object] = {}
    for metric in folds.columns.drop("valid_season"):
        summary[f"{metric}_mean"] = float(folds[metric].mean())
        summary[f"{metric}_std"] = float(folds[metric].std())
    summary[f"{primary}_per_fold"] = {
        int(season): float(value) for season, value in zip(folds["valid_season"], folds[primary])
    }
    return summary
