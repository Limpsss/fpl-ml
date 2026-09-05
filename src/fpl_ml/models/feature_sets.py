import pandas as pd


META_COLUMNS = ["season", "gameweek", "id", "stable_player_id", "web_name", "team", "position_id"]
TARGET_DIRECT_POINTS = "total_points"


# Model 1: Minimal Baseline (LightGBM / XGBoost direct points)
def get_baseline_features():
    return [
        "was_home",
        "rolling_minutes_3",
        "rolling_minutes_5",
        "rolling_xG_3",
        "rolling_xG_5",
        "rolling_xA_3",
        "rolling_xA_5",
        "rolling_points_3",
        "rolling_points_5"
    ]
