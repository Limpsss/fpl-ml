"""Minutes model: tune HGB on the season folds, then score the test season once.

    python -m fpl_ml.models.train_minutes_model tune [--n-iter 40]
    python -m fpl_ml.models.train_minutes_model test

`tune` only uses seasons before the test season. `test` refits the tuned
parameters on all of them, scores the test season and writes the result into
the same experiment file. It refuses to run twice unless given --force, so the
test season isn't turned into another validation set.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterSampler

from fpl_ml.config import FEATURES_DIR
from fpl_ml.models.common.cv import (
    VALID_SEASONS,
    baseline_cv,
    cross_validate,
    regression_metrics,
    summarise_cv,
)
from fpl_ml.models.common.experiments import (
    EXPERIMENTS_DIR,
    ExperimentResult,
    load_experiment,
    save_experiment,
)
from fpl_ml.models.common.load_split_data import load_and_split_data
from fpl_ml.models.feature_sets import get_playing_time_features

TARGET = "minutes"
# A fixture has at most 90 minutes in the data (stoppage time isn't counted)
CLIP = (0, 90)
BASELINE_COLUMN = "rolling_minutes_per_fixture_3"
TEST_SEASON_START = 2025
MODEL_DIR = "minutes"
RUN_ID = "minutes_hgb_tuned"

# The untuned setup from minutes_window_experiments.ipynb. Uses sklearn's automatic
# early stopping on a random 10 % of the training rows.
REFERENCE_PARAMS = {"max_iter": 500, "learning_rate": 0.05, "random_state": 42}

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


def make_hgb(params: dict) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**params)


def load_cv_data() -> pd.DataFrame:
    """Every season before the test season."""
    df = pd.read_csv(FEATURES_DIR / "features_master.csv", low_memory=False)
    return df[df["season_start"] < TEST_SEASON_START]


def to_python(params: dict) -> dict:
    """numpy scalars -> plain Python, so params can be saved as JSON."""
    return {key: value.item() if isinstance(value, np.generic) else value for key, value in params.items()}


def tune(n_iter: int, seed: int = 42) -> None:
    df = load_cv_data()
    feature_cols = get_playing_time_features()
    print(f"CV rows: {len(df)}, folds: {VALID_SEASONS}, features: {len(feature_cols)}")

    def evaluate(name: str, params: dict) -> dict:
        folds = cross_validate(df, feature_cols, TARGET, lambda: make_hgb(params), clip=CLIP)
        summary = summarise_cv(folds)
        print(
            f"{name}: RMSE {summary['rmse_mean']:.3f} ± {summary['rmse_std']:.3f}, "
            f"MAE {summary['mae_mean']:.3f}",
            flush=True,
        )
        return {"trial": name, "params": params, **summary}

    baseline = summarise_cv(baseline_cv(df, BASELINE_COLUMN, TARGET))
    print(f"baseline ({BASELINE_COLUMN}): RMSE {baseline['rmse_mean']:.3f}, MAE {baseline['mae_mean']:.3f}")

    reference = evaluate("reference", REFERENCE_PARAMS)
    sampler = ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=seed)
    trials = [evaluate(f"trial {i}", {**FIXED_PARAMS, **to_python(sampled)}) for i, sampled in enumerate(sampler)]
    best = min(trials, key=lambda trial: trial["rmse_mean"])

    search_path = EXPERIMENTS_DIR / MODEL_DIR / f"{RUN_ID}_search.csv"
    search_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        [
            {"trial": t["trial"], "rmse_mean": t["rmse_mean"], "rmse_std": t["rmse_std"],
             "mae_mean": t["mae_mean"], **t["params"]}
            for t in [reference, *trials]
        ]
    )
    table.sort_values("rmse_mean").to_csv(search_path, index=False)

    gain = reference["rmse_mean"] - best["rmse_mean"]
    print(
        f"\nBest of {n_iter}: {best['trial']}, RMSE {best['rmse_mean']:.3f} ± {best['rmse_std']:.3f} "
        f"(reference {reference['rmse_mean']:.3f}, gain {gain:+.3f})\n{best['params']}"
    )

    experiment = ExperimentResult(
        run_id=RUN_ID,
        model_name="HistGradientBoostingRegressor",
        target=TARGET,
        feature_cols=feature_cols,
        params=best["params"],
        cv={key: best[key] for key in ("rmse_mean", "rmse_std", "mae_mean", "rmse_per_fold")},
        baseline_cv=baseline,
        notes=(
            f"Random search, {n_iter} trials (seed {seed}), full table in {search_path.name}. "
            f"Untuned reference {REFERENCE_PARAMS}: CV RMSE {reference['rmse_mean']:.3f} "
            f"± {reference['rmse_std']:.3f}."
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
        model = make_hgb(params).fit(train_df[feature_cols], train_df[TARGET])
        predictions = np.clip(model.predict(test_df[feature_cols]), *CLIP)
        return regression_metrics(test_df[TARGET], predictions)

    experiment.test_season_start = TEST_SEASON_START
    experiment.test = score(experiment.params)
    experiment.baseline_test = regression_metrics(test_df[TARGET], test_df[BASELINE_COLUMN])
    reference_test = score(REFERENCE_PARAMS)
    experiment.notes += (
        f" Untuned reference on the test season: RMSE {reference_test['rmse']:.3f}, "
        f"MAE {reference_test['mae']:.3f}."
    )

    print(f"baseline ({BASELINE_COLUMN}): {experiment.baseline_test}")
    print(f"untuned reference: {reference_test}")
    print(f"tuned:             {experiment.test}")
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
