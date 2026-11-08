"""Appearance model: tune HGB on the season folds, then score the test season once.

    python -m fpl_ml.models.train_appearance_model tune [--n-iter 40]
    python -m fpl_ml.models.train_appearance_model test

Predicts P(class) for appearance class 0 (0 min), 1 (1-59 min), 2 (60+ min), which
equals the appearance points. Tuned on log loss.

`tune` only uses seasons before the test season. `test` refits the tuned
parameters on all of them, scores the test season and writes the result into
the same experiment file. It refuses to run twice unless given --force, so the
test season isn't turned into another validation set.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import ParameterSampler

from fpl_ml.config import FEATURES_DIR
from fpl_ml.models.common.cv import VALID_SEASONS, score_folds, summarise_cv
from fpl_ml.models.common.experiments import (
    EXPERIMENTS_DIR,
    ExperimentResult,
    load_experiment,
    save_experiment,
)
from fpl_ml.models.common.load_split_data import load_and_split_data
from fpl_ml.models.feature_sets import get_playing_time_features

TARGET = "appearance_class"
CLASSES = [0, 1, 2]
PRIMARY_METRIC = "log_loss"
TEST_SEASON_START = 2025
MODEL_DIR = "appearance"
RUN_ID = "appearance_hgb_tuned"
# Pseudo-fixtures at the training class shares, so a short history doesn't give P = 0 or 1
SMOOTHING_FIXTURES = 2

# The fixed params from appearance_classifier_experiments.ipynb (CV log loss 0.462,
# 2025 log loss 0.412). Small, regularised trees: the region the minutes search found best.
REFERENCE_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 20,
    "min_samples_leaf": 100,
    "l2_regularization": 5.0,
    "early_stopping": False,
    "random_state": 42,
}

# Early stopping is off while tuning, so max_iter is chosen by the season folds
# instead of by a random (not time-based) holdout.
FIXED_PARAMS = {"early_stopping": False, "random_state": 42}
SEARCH_SPACE = {
    "learning_rate": loguniform(0.02, 0.15),
    "max_iter": randint(200, 1501),
    "max_leaf_nodes": randint(15, 128),
    "min_samples_leaf": randint(20, 501),
    "l2_regularization": uniform(0, 10),
    "max_features": uniform(0.5, 0.5),
}


def make_hgb(params: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**params)


def appearance_metrics(y_true: pd.Series, proba: np.ndarray) -> dict[str, float]:
    """Log loss on the class probabilities, plus the error of expected appearance points."""
    expected_points = proba @ np.array(CLASSES)  # 0*P(0) + 1*P(1) + 2*P(2)
    return {
        "log_loss": float(log_loss(y_true, proba, labels=CLASSES)),
        "xap_mae": float(mean_absolute_error(y_true, expected_points)),
        "xap_rmse": float(np.sqrt(mean_squared_error(y_true, expected_points))),
    }


def rolling_shares(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
    """Baseline: the player's class shares over his last 5 player-GWs, smoothed toward
    the training class shares."""
    prior = train[TARGET].value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy()
    n = valid["rolling_fixture_count_5"].to_numpy()
    appeared = valid["rolling_appearances_per_fixture_5"].to_numpy() * n
    played_60 = valid["rolling_60min_per_fixture_5"].to_numpy() * n
    # the 3 classes: missed, played under 60, played 60+
    counts = np.column_stack([n - appeared, appeared - played_60, played_60])
    return (counts + SMOOTHING_FIXTURES * prior) / (n + SMOOTHING_FIXTURES)[:, None]


def hgb_predictor(params: dict, feature_cols: list[str]):
    """predict_fold for score_folds: fit on train, return class probabilities for valid."""
    def predict_fold(train: pd.DataFrame, valid: pd.DataFrame) -> np.ndarray:
        model = make_hgb(params).fit(train[feature_cols], train[TARGET])
        # appearance_metrics assumes the probability columns are in CLASSES order
        if list(model.classes_) != CLASSES:
            raise ValueError(f"Expected classes {CLASSES}, model has {list(model.classes_)}")
        return model.predict_proba(valid[feature_cols])
    return predict_fold


def load_cv_data() -> pd.DataFrame:
    """Every season before the test season."""
    df = pd.read_csv(FEATURES_DIR / "features_master.csv", low_memory=False)
    return df[df["season_start"] < TEST_SEASON_START]


def to_python(params: dict) -> dict:
    """numpy scalars -> plain Python, so params can be saved as JSON."""
    return {key: value.item() if isinstance(value, np.generic) else value for key, value in params.items()}


def describe(summary: dict) -> str:
    return (
        f"log loss {summary['log_loss_mean']:.4f} ± {summary['log_loss_std']:.4f}, "
        f"xAP MAE {summary['xap_mae_mean']:.4f}, xAP RMSE {summary['xap_rmse_mean']:.4f}"
    )


def tune(n_iter: int, seed: int = 42) -> None:
    df = load_cv_data()
    feature_cols = get_playing_time_features()
    print(f"CV rows: {len(df)}, folds: {VALID_SEASONS}, features: {len(feature_cols)}")

    def evaluate(name: str, params: dict) -> dict:
        folds = score_folds(df, TARGET, hgb_predictor(params, feature_cols), appearance_metrics)
        summary = summarise_cv(folds, PRIMARY_METRIC)
        print(f"{name}: {describe(summary)}", flush=True)
        return {"trial": name, "params": params, **summary}

    baseline = summarise_cv(score_folds(df, TARGET, rolling_shares, appearance_metrics), PRIMARY_METRIC)
    print(f"baseline (rolling shares, last 5): {describe(baseline)}")

    reference = evaluate("reference", REFERENCE_PARAMS)
    sampler = ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=seed)
    trials = [evaluate(f"trial {i}", {**FIXED_PARAMS, **to_python(sampled)}) for i, sampled in enumerate(sampler)]
    best = min([reference, *trials], key=lambda trial: trial[f"{PRIMARY_METRIC}_mean"])

    search_path = EXPERIMENTS_DIR / MODEL_DIR / f"{RUN_ID}_search.csv"
    search_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([
        {"trial": t["trial"],
         **{key: value for key, value in t.items() if key.endswith(("_mean", "_std"))},
         **t["params"]}
        for t in [reference, *trials]
    ])
    table.sort_values(f"{PRIMARY_METRIC}_mean").to_csv(search_path, index=False)

    gain = reference[f"{PRIMARY_METRIC}_mean"] - best[f"{PRIMARY_METRIC}_mean"]
    print(
        f"\nBest of {n_iter} trials + reference: {best['trial']}, {describe(best)} "
        f"(reference log loss {reference['log_loss_mean']:.4f}, gain {gain:+.4f})\n{best['params']}"
    )

    experiment = ExperimentResult(
        run_id=RUN_ID,
        model_name="HistGradientBoostingClassifier",
        target=TARGET,
        feature_cols=feature_cols,
        params=best["params"],
        cv={key: value for key, value in best.items() if key not in ("trial", "params")},
        baseline_cv=baseline,
        notes=(
            f"Random search, {n_iter} trials (seed {seed}), full table in {search_path.name}. "
            f"Chosen: {best['trial']}. Reference (notebook params) CV log loss "
            f"{reference['log_loss_mean']:.4f} ± {reference['log_loss_std']:.4f}. "
            "The reference params were already scored on the test season in "
            "appearance_classifier_experiments.ipynb (log loss 0.412)."
        ),
    )
    print(f"Saved {save_experiment(experiment, MODEL_DIR)}")


def test(force: bool = False) -> None:
    experiment = load_experiment(MODEL_DIR, RUN_ID)
    if experiment.test and not force:
        raise SystemExit(
            f"{RUN_ID} was already scored on the test season: {experiment.test}. "
            "Pass --force to score it again."
        )

    train_df, test_df = load_and_split_data(
        feature_file_path=FEATURES_DIR / "features_master.csv",
        test_season_start=TEST_SEASON_START,
    )
    feature_cols = experiment.feature_cols
    print(f"Train rows: {len(train_df)}, test rows ({TEST_SEASON_START}): {len(test_df)}")

    def score(params: dict) -> dict[str, float]:
        proba = hgb_predictor(params, feature_cols)(train_df, test_df)
        return appearance_metrics(test_df[TARGET], proba)

    experiment.test_season_start = TEST_SEASON_START
    experiment.test = score(experiment.params)
    experiment.baseline_test = appearance_metrics(test_df[TARGET], rolling_shares(train_df, test_df))
    if experiment.params != REFERENCE_PARAMS:
        reference_test = score(REFERENCE_PARAMS)
        print(f"reference (notebook): {reference_test}")
        experiment.notes += (
            f" Reference on the test season: log loss {reference_test['log_loss']:.4f}, "
            f"xAP MAE {reference_test['xap_mae']:.4f}."
        )

    print(f"baseline (rolling shares): {experiment.baseline_test}")
    print(f"tuned:                     {experiment.test}")
    print(f"Saved {save_experiment(experiment, MODEL_DIR)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    tune_parser = commands.add_parser("tune", help="random search on the season folds")
    tune_parser.add_argument("--n-iter", type=int, default=40)
    test_parser = commands.add_parser("test", help="score the tuned model on the test season")
    test_parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.command == "tune":
        tune(args.n_iter)
    else:
        test(args.force)


if __name__ == "__main__":
    main()
