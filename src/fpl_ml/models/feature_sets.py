import pandas as pd


META_COLUMNS = ["season", "gameweek", "id", "stable_player_id", "web_name", "team", "position_id"]
TARGET_DIRECT_POINTS = "total_points"


# Model 1: Minimal Baseline (LightGBM / XGBoost direct points) to predict expected points
def get_baseline_features() -> list:
    return [
        "was_home",
        "rolling_fixture_count_3",
        "rolling_fixture_count_5",
        "rolling_minutes_per_fixture_3",
        "rolling_minutes_per_fixture_5",
        "rolling_xG_per90_3",
        "rolling_xG_per90_5",
        "rolling_xA_per90_3",
        "rolling_xA_per90_5",
        "rolling_points_per_fixture_3",
        "rolling_points_per_fixture_5",
    ]

# Model 2: Predicting minuts and appearance points
def get_playing_time_features():
    return [
        "was_home",
        "position_id",
        "rolling_fixture_count_3",
        "rolling_fixture_count_5",
        "rolling_minutes_per_fixture_3",
        "rolling_minutes_per_fixture_5",
        # Add these once you calculate them:
        # "rolling_appearances_per_fixture_3",
        # "rolling_appearances_per_fixture_5",
        # "rolling_starts_per_fixture_3",
        # "rolling_starts_per_fixture_5",
    ]