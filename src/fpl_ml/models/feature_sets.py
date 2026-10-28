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

# Model 2: Predicting minutes (chosen in notebooks/minutes_window_experiments.ipynb, section E)
def get_playing_time_features() -> list:
    return [
        # Rolling history
        "rolling_fixture_count_3",
        "rolling_fixture_count_5",
        "rolling_minutes_per_fixture_3",
        "rolling_minutes_per_fixture_5",
        "rolling_appearances_per_fixture_3",
        "rolling_appearances_per_fixture_5",
        # Last GW
        "minutes_last_gw",
        "started_last_gw",
        # Long history
        "minutes_per_fixture_10",
        "season_minutes_per_fixture",
        # Discipline
        "red_last_gw",
        "reds_last_3",
        "yellow_ban",
        "season_yellows",
        # Market
        "price",
        "price_change",
        "log_selected",
        "net_transfers_pct",
        "transfers_in_pct",
        "transfers_out_pct",
    ]
