"""The player-gameweek table every lagged feature is built from, and the helpers that lag it.

Each fixture column is aggregated to `gameweek_<column>`. List what exists with
`python -m fpl_ml.data.features.history`, and refer to a column with gw("<fixture column>")
so a name that isn't aggregated fails with a clear message.
"""

import pandas as pd
from fpl_ml.data import column_map as cm


GROUP_COLUMNS = ["stable_player_id", "season_start", "gameweek"]
PREFIX = "gameweek_"

SOURCE_GAME_IDS = {"whoscored_minutes": "whoscored_game_id", "understat_minutes": "understat_match_id"}

# How each fixture column becomes one player-GW value
FIRST = cm.FPL_MARKET  # price, ownership and transfers going into the GW
# Summed with min_count=1: a GW where every value is NaN stays NaN, not 0
SUMS = (
    cm.FPL_SCORING
    + ["appearance", "played_60_min", "whoscored_started"]  # from targets.add_targets
    + [f"whoscored_{column}" for column in cm.WHOSCORED_SHOOTING + cm.WHOSCORED_CREATING
       + cm.WHOSCORED_DEFENDING + cm.WHOSCORED_SET_PIECES + cm.WHOSCORED_INVOLVEMENT]
    + [f"understat_{column}" for column in cm.UNDERSTAT_PLAYER]
    + list(SOURCE_GAME_IDS)
)
# Every column build_player_gameweeks produces besides GROUP_COLUMNS
PLAYER_GW_COLUMNS = [PREFIX + column for column in FIRST + SUMS] + [PREFIX + "fixture_count"]


def gw(column: str) -> str:
    """Player-GW name of a fixture column: gw("total_points") -> "gameweek_total_points"."""
    name = PREFIX + column
    if name not in PLAYER_GW_COLUMNS:
        raise KeyError(f"{column!r} isn't aggregated per player-GW; add it to FIRST or SUMS in history.py")
    return name


def required_columns() -> list[str]:
    """Fixture columns build_player_gameweeks needs (the source minutes are built from the game ids)."""
    inputs = GROUP_COLUMNS + FIRST + [column for column in SUMS if column not in SOURCE_GAME_IDS]
    return inputs + list(SOURCE_GAME_IDS.values())


def build_player_gameweeks(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fixture rows into one row per player-gameweek, so double GWs count once.

    Rows are sorted by player, season and gameweek, which the lagged features rely on.
    """
    missing_columns = sorted(set(required_columns()) - set(df.columns))
    if missing_columns:
        raise ValueError(
            "Cannot build player-gameweek history; missing columns: "
            f"{missing_columns}"
        )

    df = df.assign(**{
        minutes_column: df["minutes"].where(df[game_id].notna())
        for minutes_column, game_id in SOURCE_GAME_IDS.items()
    })
    grouped = df.groupby(GROUP_COLUMNS, sort=False)
    player_gameweeks = pd.concat([
        grouped[FIRST].first(),
        grouped[SUMS].sum(min_count=1),
        grouped.size().rename("fixture_count"),
    ], axis=1).add_prefix(PREFIX)

    return (
        player_gameweeks
            .reset_index()
            .sort_values(GROUP_COLUMNS)
            .reset_index(drop=True)
    )


def lag(player_gw: pd.DataFrame, column: str) -> pd.Series:
    return player_gw.groupby("stable_player_id", sort=False)[column].shift(1)


def lag_within_season(player_gw: pd.DataFrame, column: str) -> pd.Series:
    """Value from the player's previous player-GW in the same season (NaN in his first GW of each season)."""
    player_season = [player_gw["stable_player_id"], player_gw["season_start"]]
    return player_gw.groupby(player_season, sort=False)[column].shift(1)


def lagged_rolling_sum(player_gw: pd.DataFrame, column: str, window: int) -> pd.Series:
    """Sum over the player's previous `window` player-GWs, excluding the current GW."""
    by_player = player_gw["stable_player_id"]
    previous = player_gw.groupby(by_player, sort=False)[column].shift(1)
    # groupby().rolling() returns rows grouped by player with a (player, row) index:
    # drop the player level and restore the original row order
    return (
        previous.groupby(by_player, sort=False)
        .rolling(window, min_periods=1).sum()
        .reset_index(level=0, drop=True)
        .reindex(player_gw.index)
    )


def lagged_season_sum(player_gw: pd.DataFrame, column: str) -> pd.Series:
    """Player's total of `column` this season excluding the current GW.
    """
    player_season = [player_gw["stable_player_id"], player_gw["season_start"]]
    through_this_gw = player_gw.groupby(player_season)[column].cumsum()
    return through_this_gw.groupby(player_season).shift(1)


def per_fixture(total: pd.Series, fixtures: pd.Series) -> pd.Series:
    return total / fixtures.where(fixtures > 0)


# every column build_player_gameweeks produces plus the group keys
if __name__ == "__main__":
    print("Player-GW columns (use gw('<fixture column>') in feature modules):")
    print("\n".join(PLAYER_GW_COLUMNS))
