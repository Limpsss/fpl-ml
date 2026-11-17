import pandas as pd
from fpl_ml.data.features.history import gw, lag, lagged_rolling_sum, lagged_season_sum, per_fixture

ROLLING_WINDOWS = [3, 5]


def attacking_features(player_gw: pd.DataFrame) -> pd.DataFrame:
    """Attacking stats, such as goals, assists, shots, big chances, etc."""

    columns = {}

    for window in ROLLING_WINDOWS:
        # Understat xG/xA (2017-18 on). TODO: rescale within each season before pooling
        xg = lagged_rolling_sum(player_gw, gw("understat_xg"), window)
        xa = lagged_rolling_sum(player_gw, gw("understat_xa"), window)
        # Minutes in games Understat covered; NaN when no prior GW in the window has any
        covered_minutes = lagged_rolling_sum(player_gw, gw("understat_minutes"), window)
        has_xg_history = covered_minutes.notna()

        # Divide by covered minutes only, so a window that reaches back into 2016-17
        # (no Understat) is not diluted. Zero covered minutes gives 0 (like the other
        # rates); no covered history stays NaN.
        minutes = covered_minutes.where(covered_minutes > 0)
        columns[f"rolling_xG_per90_{window}"] = (
            (90 * xg / minutes).fillna(0).where(has_xg_history)
        )
        columns[f"rolling_xA_per90_{window}"] = (
            (90 * xa / minutes).fillna(0).where(has_xg_history)
        )

    return pd.DataFrame(columns, index=player_gw.index)
