import pandas as pd
from fpl_ml.data.features.history import lag, lagged_rolling_sum, lagged_season_sum, per_fixture

ROLLING_WINDOWS = [3, 5]


def attacking_features(player_gw: pd.DataFrame) -> pd.DataFrame:
    """Attacking stats, such as goals, assists, shots, big chances, etc."""

    columns = {}

    for window in ROLLING_WINDOWS:
        # FUTURE TODO: SCRAPE xG, xA, FOR ALL GAMEWEEKS FROM E.G. UNDERSTAT
        xg = lagged_rolling_sum(player_gw, "gameweek_xG", window)
        xa = lagged_rolling_sum(player_gw, "gameweek_xA", window)
        # NaN when no prior GW in the window has xG data.
        xg_minutes = lagged_rolling_sum(player_gw, "gameweek_xG_minutes", window)
        has_xg_history = xg_minutes.notna()

        # Divide by minutes in xG-tracked fixtures only, so a window that spans
        # 2021-22 -> 2022-23 is not diluted by untracked minutes. Zero tracked
        # minutes gives 0 (like the other rates); no tracked history stays NaN.
        tracked_minutes = xg_minutes.where(xg_minutes > 0)
        columns[f"rolling_xG_per90_{window}"] = (
            (90 * xg / tracked_minutes).fillna(0).where(has_xg_history)
        )
        columns[f"rolling_xA_per90_{window}"] = (
            (90 * xa / tracked_minutes).fillna(0).where(has_xg_history)
        )

    return pd.DataFrame(columns, index=player_gw.index)
