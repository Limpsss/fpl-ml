import pandas as pd
from fpl_ml.data.features.history import gw, lag, lagged_rolling_sum, lagged_season_sum, per_fixture

ROLLING_WINDOWS = [3, 5]


def points_features(player_gw: pd.DataFrame) -> pd.DataFrame:
    """Recent FPL points per fixture."""

    columns = {}

    for window in ROLLING_WINDOWS:
        fixtures = lagged_rolling_sum(player_gw, gw("fixture_count"), window)
        points = lagged_rolling_sum(player_gw, gw("total_points"), window)

        columns[f"rolling_points_per_fixture_{window}"] = per_fixture(points, fixtures).fillna(0) # fill na or not?

    return pd.DataFrame(columns, index=player_gw.index)
