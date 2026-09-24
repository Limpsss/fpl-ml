import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from fpl_ml.config import FEATURES_DIR
from fpl_ml.models.feature_sets import (
    META_COLUMNS,
    TARGET_DIRECT_POINTS,
    get_baseline_features,
)


def load_and_split_data(
    feature_file_path: Path, test_season_start: int = 2025
):
    """
        Loads master feature matrix, extracts baseline features, and performs a
        time-based train/test split.
    """
    df = pd.read_csv(feature_file_path)

    feature_cols = get_baseline_features()

    # Train on past seasons, test on target season
    train_mask = df["season_start"] < test_season_start
    test_mask = df["season_start"] == test_season_start

    X_train = df.loc[train_mask, feature_cols]
    y_train = df.loc[train_mask, TARGET_DIRECT_POINTS]

    X_test = df.loc[test_mask, feature_cols]
    y_test = df.loc[test_mask, TARGET_DIRECT_POINTS]

    meta_train = df.loc[train_mask, META_COLUMNS]
    meta_test = df.loc[test_mask, META_COLUMNS]

    return X_train, y_train, X_test, y_test, meta_train, meta_test


def evaluate_baseline_models(X_train, y_train, X_test, y_test):
    # Heuristic baseline model
    heuristic_preds = X_test["rolling_points_per_fixture_5"]
    heuristic_mse = mean_squared_error(y_test, heuristic_preds)
    print(f"Heuristic baseline (5-GW Avg) MSE: {heuristic_mse:.4f}")

    # Linear regression baseline model
    linear_model = LinearRegression().fit(X_train, y_train)
    linear_preds = linear_model.predict(X_test)
    lienar_mse = mean_squared_error(y_test, linear_preds)
    print(f"Linear regression baseline MSE: {lienar_mse:.4f}")

    # Random Forest baseline model
    forest_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        max_depth=10
    )
    forest_model.fit(X_train, y_train)
    forest_preds = forest_model.predict(X_test)
    forest_mse = mean_squared_error(y_test, forest_preds)
    print(f"Random forest baseline MSE: {forest_mse:.4f}")

def main():
    X_train, y_train, X_test, y_test, meta_train, meta_test = (
        load_and_split_data(FEATURES_DIR / "features_master.csv")
    )
    print(f"Training features shape: {X_train.shape}")
    print(f"Testing features shape: {X_test.shape}")
    print(f"Training target shape: {y_train.shape}")
    print(f"Testing target shape: {y_test.shape}")

    evaluate_baseline_models(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()
