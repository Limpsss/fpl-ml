import pandas as pd
from pathlib import Path
from fpl_ml.config import PROCESSED_DIR, FEATURES_DIR


# xG/xA only exist from 2022-23; these rolling features stay NaN without that history.
XG_ROLLING_PREFIXES = ("rolling_xG_", "rolling_xA_")


def load_processed_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)





def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pre-gameweek rolling features to each player-fixture row.

    History is first aggregated to one row per player-gameweek to handle double GWs.
    """
    df = df.copy()
    old_rolling_columns = [
        column for column in df.columns if column.startswith("rolling_")
    ]
    df = df.drop(columns=old_rolling_columns)

    player_gameweeks = aggregate_player_gameweeks(df)

    def rolling_sum(column: str, window: int) -> pd.Series:
        return player_gameweeks.groupby("stable_player_id", sort=False)[
            column
        ].transform(
            lambda x: x.shift(1)
            .rolling(window, min_periods=1)
            .sum()
        )

    # Rates use the summed outcomes and exposures from the prior player-GWs.
    # This weights double gameweeks by their actual number of fixtures/minutes.
    for window in [1, 3, 5]:
        fixture_count = rolling_sum("gameweek_fixture_count", window)
        points = rolling_sum("gameweek_points", window)
        minutes = rolling_sum("gameweek_minutes", window)
        xg = rolling_sum("gameweek_xG", window)
        xa = rolling_sum("gameweek_xA", window)
        appearances = rolling_sum("gameweek_appearances", window)
        starts = rolling_sum("gameweek_starts", window)
        # Rolling sums skip NaN, so this is NaN only when no prior GW in the
        # window has xG data.
        xg_minutes = rolling_sum("gameweek_xG_minutes", window)
        has_xg_history = xg_minutes.notna()

        player_gameweeks[f"rolling_fixture_count_{window}"] = fixture_count
        player_gameweeks[f"rolling_points_per_fixture_{window}"] = (
            points / fixture_count.where(fixture_count > 0)
        )
        player_gameweeks[f"rolling_minutes_per_fixture_{window}"] = (
            minutes / fixture_count.where(fixture_count > 0)
        )
        player_gameweeks[f"rolling_appearances_per_fixture_{window}"] = (
            appearances / fixture_count.where(fixture_count > 0)
        )
        player_gameweeks[f"rolling_starts_per_fixture_{window}"] = (
            starts / fixture_count.where(fixture_count > 0)
        )
        # Divide by minutes in xG-tracked fixtures only, so a window that spans
        # 2021-22 -> 2022-23 is not diluted by untracked minutes. Zero tracked
        # minutes gives 0 (like the other rates); no tracked history stays NaN.
        tracked_minutes = xg_minutes.where(xg_minutes > 0)
        player_gameweeks[f"rolling_xG_per90_{window}"] = (
            (90 * xg / tracked_minutes).fillna(0).where(has_xg_history)
        )
        player_gameweeks[f"rolling_xA_per90_{window}"] = (
            (90 * xa / tracked_minutes).fillna(0).where(has_xg_history)
        )

    group_columns = ["stable_player_id", "season", "gameweek"]
    rolling_columns = [
        column for column in player_gameweeks.columns
        if column.startswith("rolling_")
    ]
    rolling_features = player_gameweeks[group_columns + rolling_columns]

    # A many-to-one join gives every fixture in a player-gameweek the same
    # pre-gameweek history while retaining the fixture-level target rows.
    df = df.merge(
        rolling_features,
        on=group_columns,
        how="left",
        validate="many_to_one",
        sort=False,
    )
    # Missing history means 0 for the other rates; xG/xA keep NaN (see above).
    fill_columns = [
        column for column in rolling_columns
        if not column.startswith(XG_ROLLING_PREFIXES)
    ]
    df[fill_columns] = df[fill_columns].fillna(0)

    return df


def features_main():
    df = load_processed_data(PROCESSED_DIR / "player_data.csv")
    df = drop_unrelevant_features(df)
    df = mask_untracked_stats(df)
    df = build_features(df)
    raise ValueError
    
    df = add_rolling_features(df)

    output_path = FEATURES_DIR / "features_master.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Saved master feature dataset to {output_path}")


if __name__ == "__main__":
    features_main()
