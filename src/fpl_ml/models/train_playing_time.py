import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
)

from fpl_ml.config import FEATURES_DIR
from fpl_ml.models.common.load_split_data import load_and_split_data
from fpl_ml.models.feature_sets import get_playing_time_features


# Playing-time model plan
#
# Each row in features_master.csv represents one player in one fixture. Build
# and evaluate the playing-time predictions at this same fixture level; add
# fixture predictions together later for a player's gameweek total.
#
# There are two related, but different, predictions to make:
#
#   1. Minutes model (regression)
#      Target: the fixture's actual `minutes`, including zeroes.
#      Output: a number of expected minutes, such as 68.4.
#
#   2. Appearance-points model (classification)
#      Target: an appearance class derived from actual minutes:
#          0 minutes       -> class 0 (0 appearance points)
#          1-59 minutes    -> class 1 (1 appearance point)
#          60+ minutes    -> class 2 (2 appearance points)
#      Output: probabilities for each class. Convert these into expected
#      appearance points with P(class 1) + 2 * P(class 2).
#
# Why keep them separate? Expected minutes is a continuous quantity, while
# appearance points change in steps at 0 and 60 minutes. For example, an
# expected 45 minutes does not tell us whether the player is likely to play
# 45 minutes, or is just as likely to play 90 as to play 0. The classifier
# estimates those appearance probabilities directly. Both models can start
# with the same pre-fixture feature columns, but they have different targets
# and should be evaluated separately.
#
# Step 1: Prepare the targets and a single chronological train/test split.
#   - Use `minutes` for the regression target, retaining zero-minute rows.
#   - Derive the 0/1/2 appearance class from `minutes` for the classifier.
#   - Use the same time-based split for both models so their results are
#     comparable and no future gameweeks enter training features.
#
# Step 2: Establish simple baselines before trying more complex models.
#   - Minutes: predict `rolling_minutes_per_fixture_5` and measure its error.
#   - Appearance: start with a simple class-probability baseline, then compare
#     it with a classifier. A baseline shows whether ML adds value.
#
# Step 3: Fit and evaluate the two first-pass models.
#   - Fit a regressor on minutes; report MAE and RMSE, including a comparison
#     against the rolling-minutes baseline.
#   - Fit a classifier on the 0/1/2 appearance class. Use its probabilities,
#     not just its most likely class, to calculate expected appearance points.
#     Evaluate expected-points error and probability quality/calibration.
#
# Step 4: Use validation and error analysis to decide what to improve.
#   Check performance by position and by whether the player actually appeared.
#   Then add useful lagged features such as recent start and appearance rates.
#   Only use information that would have been available before the fixture.
#
# Step 5: Keep the outputs distinct for downstream use.
#   Sum fixture-level expected minutes and expected appearance points across a
#   double gameweek. The points model can use the appearance prediction, while
#   other point components (such as xG) can use expected minutes.


def _regression_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
    }


def train_minutes_model(train_df: pd.DataFrame, test_df: pd.DataFrame):
        feature_cols = get_playing_time_features()
        
        X_train = train_df[feature_cols]
        y_train = train_df["minutes"]

        X_test = test_df[feature_cols]
        y_test = test_df["minutes"]

        models: dict[str, object] = {}

        baseline = X_test["rolling_minutes_per_fixture_5"]
        baseline_metrics = _regression_metrics(y_test, baseline)
        print(f"\nMinutes Baseline (rolling minutes 5)\n{baseline_metrics}")

        

        forest_model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            max_depth=10,
            n_jobs=-1,
        )
        forest_model.fit(X_train, y_train)
        forest_preds = forest_model.predict(X_test)
        



def main() -> None:
    """Run both playing-time models on one shared chronological split."""
    train_df, test_df = load_and_split_data(
        feature_file_path=FEATURES_DIR / "features_master.csv",
    )
    print(f"Playing-time rows: train={len(train_df)}, test={len(test_df)}")

    train_minutes_model(train_df, test_df)
    return

if __name__ == "__main__":
    main()
