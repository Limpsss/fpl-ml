import pandas as pd
from fpl_ml.data.features.history import gw, lagged_rolling_sum

# Short xG/xA windows, kept for the existing feature sets
ROLLING_WINDOWS = [3, 5]

LONG_WINDOW = 38
SHORT_WINDOW = 10

# Per-90 stats for the goals model, by source. Chosen in goals_experiments.ipynb
# (correlation pruning, then whether a stat predicts next seasons goals)
UNDERSTAT_RATES = ["npxg", "headed_xg", "set_piece_xg", "xg_chain"]
WHOSCORED_RATES = ["shots", "shots_in_box", "box_touches", "shots_in_six_yard_box", "touches"]
SHORT_WINDOW_RATES = {"understat": ["npxg"], "whoscored": ["box_touches"]}


def rolling_rate(player_gw: pd.DataFrame, stat: str, source: str, window: int) -> pd.Series:
    """Per 90 of `source`_`stat` over the last `window` player-GWs.

    Divides by minutes in games that `source` covered only, so a window that reaches
    games the source has no data for (Understat before 2017-18) is not diluted.
    NaN when no game in the window was covered; 0 when covered but no minutes.
    """
    total = lagged_rolling_sum(player_gw, gw(f"{source}_{stat}"), window)
    covered_minutes = lagged_rolling_sum(player_gw, gw(f"{source}_minutes"), window)
    minutes = covered_minutes.where(covered_minutes > 0)
    return (90 * total / minutes).fillna(0).where(covered_minutes.notna())


def attacking_features(player_gw: pd.DataFrame) -> pd.DataFrame:
    columns = {}
    for window in ROLLING_WINDOWS:
        # Understat xG/xA (2017-18 on). TODO: rescale within each season before pooling
        columns[f"rolling_xG_per90_{window}"] = rolling_rate(player_gw, "xg", "understat", window)
        columns[f"rolling_xA_per90_{window}"] = rolling_rate(player_gw, "xa", "understat", window)

    rates_by_window = {
        LONG_WINDOW: {"understat": UNDERSTAT_RATES, "whoscored": WHOSCORED_RATES},
        SHORT_WINDOW: SHORT_WINDOW_RATES,
    }
    for window, rates in rates_by_window.items():
        for source, stats in rates.items():
            for stat in stats:
                columns[f"rolling_{stat}_per90_{window}"] = rolling_rate(player_gw, stat, source, window)
        # How much evidence the rates rest on: the model can learn its own shrinkage per position
        columns[f"rolling_understat_minutes_{window}"] = lagged_rolling_sum(
            player_gw, gw("understat_minutes"), window
        )

    columns[f"rolling_penalties_taken_{LONG_WINDOW}"] = lagged_rolling_sum(
        player_gw, gw("whoscored_penalties_taken"), LONG_WINDOW
    )

    return pd.DataFrame(columns, index=player_gw.index)
