import pandas as pd
from fpl_ml.data.features.history import lag, lagged_rolling_sum, lagged_season_sum, per_fixture

ROLLING_WINDOWS = [3, 5]
LONG_WINDOW = 10


def playing_time_features(player_gw: pd.DataFrame) -> pd.DataFrame:
    """How much the player has been playing. All from previous player-GWs.

    Missing history:
        - rolling_* are 0, and rolling_fixture_count_n = 0 marks that there was no history.
        - last-GW, 10-GW and season-to-date rates stay NaN (no fixture count to mark it).
    """
    columns = {}
    fixtures_last_gw = lag(player_gw, "gameweek_fixture_count")
    columns["minutes_last_gw"] = per_fixture(lag(player_gw, "gameweek_minutes"), fixtures_last_gw)
    columns["started_last_gw"] = per_fixture(lag(player_gw, "gameweek_starts"), fixtures_last_gw)

    for window in ROLLING_WINDOWS:
        fixtures = lagged_rolling_sum(player_gw, "gameweek_fixture_count", window)
        minutes = lagged_rolling_sum(player_gw, "gameweek_minutes", window)
        played_60 = lagged_rolling_sum(player_gw, "gameweek_played_60_min", window)
        appearances = lagged_rolling_sum(player_gw, "gameweek_appearances", window)
        starts = lagged_rolling_sum(player_gw, "gameweek_starts", window)

        columns[f"rolling_fixture_count_{window}"] = fixtures.fillna(0)
        columns[f"rolling_minutes_per_fixture_{window}"] = per_fixture(minutes, fixtures).fillna(0)
        columns[f"rolling_60min_per_fixture_{window}"] = per_fixture(played_60, fixtures).fillna(0)
        columns[f"rolling_appearances_per_fixture_{window}"] = per_fixture(appearances, fixtures).fillna(0)
        # Not in the minutes model (no gain in CV), kept for experiments
        columns[f"rolling_starts_per_fixture_{window}"] = per_fixture(starts, fixtures).fillna(0)

    columns[f"minutes_per_fixture_{LONG_WINDOW}"] = per_fixture(
        lagged_rolling_sum(player_gw, "gameweek_minutes", LONG_WINDOW),
        lagged_rolling_sum(player_gw, "gameweek_fixture_count", LONG_WINDOW),
    )
    columns["season_minutes_per_fixture"] = per_fixture(
        lagged_season_sum(player_gw, "gameweek_minutes"),
        lagged_season_sum(player_gw, "gameweek_fixture_count"),
    )

    return pd.DataFrame(columns, index=player_gw.index)
