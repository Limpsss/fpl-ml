import pandas as pd


GROUP_COLUMNS = ["stable_player_id", "season", "gameweek"]

# Aggregated columns are named gameweek_* so they can't be confused with fixture-level
# columns of the same name (a double GW can have 180 gameweek_minutes).
PLAYER_GW_AGGREGATIONS = {
    # output column:             (fixture column, how)
    "season_start":               ("season_start", "first"),
    "gameweek_fixture_count":     ("minutes", "size"),
    "gameweek_minutes":           ("minutes", "sum"),
    "gameweek_played_60_min":     ("played_60_min", "sum"),
    "gameweek_appearances":       ("appearance", "sum"),
    "gameweek_starts":            ("whoscored_started", "sum"),
    "gameweek_points":            ("total_points", "sum"),
    "gameweek_yellows":           ("yellow_cards", "sum"),
    "gameweek_reds":              ("red_cards", "sum"),
    "gameweek_value":             ("value", "first"),
    "gameweek_selected":          ("selected", "first"),
    "gameweek_transfers_in":      ("transfers_in", "first"),
    "gameweek_transfers_out":     ("transfers_out", "first"),
    "gameweek_transfers_balance": ("transfers_balance", "first"),
}
# Summed with min_count=1 so a GW where the stat wasn't recorded stays NaN instead of 0
PLAYER_GW_NAN_AWARE_SUMS = {
    # output column:      fixture column
    "gameweek_xG":         "expected_goals",
    "gameweek_xA":         "expected_assists",
    "gameweek_xG_minutes": "xG_minutes",
}
# Built inside aggregate_player_gameweeks
DERIVED_COLUMNS = {"xG_minutes"}


def required_columns() -> list[str]:
    columns = (
        GROUP_COLUMNS
        + [column for column, _ in PLAYER_GW_AGGREGATIONS.values()]
        + [column for column in PLAYER_GW_NAN_AWARE_SUMS.values() if column not in DERIVED_COLUMNS]
    )
    return list(dict.fromkeys(columns))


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

    # Minutes played in fixtures where xG/xA were recorded: the per-90 denominator
    df = df.assign(xG_minutes=df["minutes"].where(df["expected_goals"].notna()))
    grouped = df.groupby(GROUP_COLUMNS, sort=False)

    player_gameweeks = grouped.agg(**PLAYER_GW_AGGREGATIONS)
    # sum turns an all-NaN gameweek into 0, min_count=1 keeps it NaN
    nan_aware_sums = (
        grouped[list(PLAYER_GW_NAN_AWARE_SUMS.values())]
        .sum(min_count=1)
        # rename example: 'expected_goals' -> 'gameweek_xG'
        .rename(columns={source: output for output, source in PLAYER_GW_NAN_AWARE_SUMS.items()})
    )
    player_gameweeks = (
        player_gameweeks.join(nan_aware_sums)
        .reset_index()
        .sort_values(["stable_player_id", "season_start", "gameweek"])
        .reset_index(drop=True)
    )

    return player_gameweeks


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