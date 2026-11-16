"""These columns are per-fixture outcomes. The models use them as targets (e.g.
appearance_class), and history.py sums them into each player-gameweek.
"""

import numpy as np
import pandas as pd

FALLBACK_START_MINUTES = 46


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1 appearance point for any minutes, 2 for 60+ (FPL scoring)
    df["appearance"] = (df["minutes"] > 0).astype(int)
    df["played_60_min"] = (df["minutes"] >= 60).astype(int)
    # 0 minutes -> 0, 1-59 -> 1, 60+ -> 2
    df["appearance_class"] = np.select([df["minutes"] == 0, df["minutes"] < 60], [0, 1], default=2)
    # Fill started column with fallback since WhoScored has 4 missing games.
    df["whoscored_started"] = (
        df["whoscored_started"].astype("boolean")
        .fillna(df["minutes"] >= FALLBACK_START_MINUTES)
        .astype(int)
    )
    return df
