import pandas as pd
import numpy as np

# FPL started publishing these stats at 2022-23 GW16; earlier GWs that season
# hold 0 instead of a missing value. Seasons before 2022-23 are already NaN.
# TODO: fix this in fpl-data repo
UNTRACKED_STAT_COLUMNS = [
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
    "starts",
]
FIRST_TRACKED_SEASON = "2022-23"
FIRST_TRACKED_GAMEWEEK = 16

# FPL's `starts` is missing before 2022-23 GW16 (see above).
# "Played at least 46 minutes" matches it ~98.6% of the time where it exists.
# TODO: check whoscored 'started' column, might have data for all seasons
# if so, use that instead of fpl 'starts' and this proxy
STARTS_PROXY_MIN_MINUTES = 46


def clean_fixtures(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = mask_untracked_stats(df)
    df = add_playing_columns(df)
    return df


def mask_untracked_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the placeholder zeros to 'NaN' FPL recorded before it tracked these stats."""
    # safeguard in case future values for a column are ints
    df[UNTRACKED_STAT_COLUMNS] = df[UNTRACKED_STAT_COLUMNS].astype("float64")
    untracked = (
        (df["season"] == FIRST_TRACKED_SEASON)
        & (df["gameweek"] < FIRST_TRACKED_GAMEWEEK)
    )
    df.loc[untracked, UNTRACKED_STAT_COLUMNS] = float("nan")
    return df


def add_playing_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Appearance = 1 or 0
    df["appearance"] = (df["minutes"] > 0).astype(int)
    # Start = 1 or 0, derived from minutes so it exists for every season
    df["starts_proxy"] = (df["minutes"] >= STARTS_PROXY_MIN_MINUTES).astype(int)
    # Appearance class: # 0 minutes -> 0, 1-59 -> 1, 60+ -> 2
    df["appearance_class"] = np.select([df["minutes"] == 0, df["minutes"] < 60], [0, 1], default=2)
    df["played_60_min"] = (df["minutes"] >= 60).astype(int)
    return df
