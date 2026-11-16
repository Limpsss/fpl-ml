import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from fpl_ml.config import FEATURES_DIR
from fpl_ml.models.common.load_split_data import load_and_split_data
from fpl_ml.models.feature_sets import (
    TARGET_DIRECT_POINTS,
    get_baseline_features,
)


def train_points_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, object]:
    """Fit and evaluate the direct-points baseline using a shared data split."""
    feature_cols = get_baseline_features()
    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_DIRECT_POINTS]
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_DIRECT_POINTS]

    models: dict[str, object] = {}

    # Heuristic baseline: predict the player's recent average points per fixture.
    heuristic_preds = X_test["rolling_points_per_fixture_5"]
    heuristic_mse = mean_squared_error(y_test, heuristic_preds)
    print(f"Points rolling baseline (5-GW Avg) MSE: {heuristic_mse:.4f}")

    linear_model = LinearRegression().fit(X_train, y_train)
    linear_preds = linear_model.predict(X_test)
    linear_mse = mean_squared_error(y_test, linear_preds)
    print(f"Points linear regression MSE: {linear_mse:.4f}")
    models["linear_regression"] = linear_model

    forest_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        max_depth=10,
        n_jobs=-1,
    )
    forest_model.fit(X_train, y_train)
    forest_preds = forest_model.predict(X_test)
    forest_mse = mean_squared_error(y_test, forest_preds)
    print(f"Points random forest MSE: {forest_mse:.4f}")
    models["random_forest"] = forest_model

    return {
        "models": models,
        "metrics": {
            "rolling_baseline_mse": heuristic_mse,
            "linear_regression_mse": linear_mse,
            "random_forest_mse": forest_mse,
        },
    }


def main() -> None:
    """Allow this model to be run on its own during experimentation."""
    train_df, test_df = load_and_split_data(
        feature_file_path=FEATURES_DIR / "features_master.parquet",
    )
    train_points_model(train_df, test_df)


if __name__ == "__main__":
    main()
