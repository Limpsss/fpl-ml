"""Appearance model: tune HGB on the season folds, then score the test season once.

    python -m fpl_ml.models.train_appearance_model tune [--n-iter 40]
    python -m fpl_ml.models.train_appearance_model test

`tune` only uses seasons before the test season. `test` refits the tuned
parameters on all of them, scores the test season and writes the result into
the same experiment file. It refuses to run twice unless given --force, so the
test season isn't turned into another validation set.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error

from fpl_ml.config import FEATURES_DIR
from fpl_ml.data.features.history import GROUP_COLUMNS, lagged_rolling_sum, per_fixture
from fpl_ml.models.common.cv import VALID_SEASONS, season_folds
from fpl_ml.models.feature_sets import get_playing_time_features

TEST_SEASON_START = 2025
TARGET = "appearance_class"
CLASSES = [0, 1, 2]


def load_cv_data() -> pd.DataFrame:
    """Every season before the test season."""
    df = pd.read_csv(FEATURES_DIR / "features_master.csv", low_memory=False)
    return df[df["season_start"] < TEST_SEASON_START]


def tune(n_iter: int, seed: int = 42) -> None:
    df = load_cv_data()
    feature_cols = get_playing_time_features()
    print(f"CV rows: {len(df)}, folds: {VALID_SEASONS}, features: {len(feature_cols)}")


def test(force: bool = False) -> None:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tune_parser = commands.add_parser("tune", help="random search on the season folds")
    tune_parser.add_argument("--n-iter", type=int, default=40)
    test_parser = commands.add_parser("test", help="score the tuned model on the test season")
    test_parser.add_argument("--force", action="score_true")
    args = parser.parse_args()

    if args.command == "tune":
        tune(args.n_iter)
    else:
        test(args.force)


if __name__ == "__main__":
    main()