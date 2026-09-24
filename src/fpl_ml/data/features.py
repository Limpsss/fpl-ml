import pandas as pd
from pathlib import Path
from fpl_ml.config import PROCESSED_DIR, FEATURES_DIR


def load_processed_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def aggregate_player_gameweeks(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fixture outcomes into one historical row per player-gameweek."""
    group_columns = ["stable_player_id", "season", "gameweek"]
    required_columns = group_columns + [
        "season_start",
        "expected_goals",
        "expected_assists",
        "total_points",
        "minutes",
    ]
    missing_columns = sorted(set(required_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(
            "Cannot build player-gameweek history; missing columns: "
            f"{missing_columns}"
        )

    player_gameweeks = (
        df.groupby(group_columns, as_index=False, sort=False)
        .agg(
            season_start=("season_start", "first"),
            gameweek_fixture_count=("stable_player_id", "size"),
            gameweek_xG=("expected_goals", "sum"),
            gameweek_xA=("expected_assists", "sum"),
            gameweek_points=("total_points", "sum"),
            gameweek_minutes=("minutes", "sum"),
        )
        .sort_values(["stable_player_id", "season_start", "gameweek"])
        .reset_index(drop=True)
    )

    # print(
    #     player_gameweeks.loc[
    #         (player_gameweeks["season"] == "2025-26") &
    #         (player_gameweeks["gameweek"] == 26) &
    #         (player_gameweeks["stable_player_id"] == 224117)
    #     ]
    # )
    # raise ValueError
    return player_gameweeks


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
    for window in [3, 5]:
        fixture_count = rolling_sum("gameweek_fixture_count", window)
        points = rolling_sum("gameweek_points", window)
        minutes = rolling_sum("gameweek_minutes", window)
        xg = rolling_sum("gameweek_xG", window)
        xa = rolling_sum("gameweek_xA", window)

        player_gameweeks[f"rolling_fixture_count_{window}"] = fixture_count
        player_gameweeks[f"rolling_points_per_fixture_{window}"] = (
            points / fixture_count.where(fixture_count > 0)
        )
        player_gameweeks[f"rolling_minutes_per_fixture_{window}"] = (
            minutes / fixture_count.where(fixture_count > 0)
        )
        player_gameweeks[f"rolling_xG_per90_{window}"] = (
            90 * xg / minutes.where(minutes > 0)
        )
        player_gameweeks[f"rolling_xA_per90_{window}"] = (
            90 * xa / minutes.where(minutes > 0)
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
    df[rolling_columns] = df[rolling_columns].fillna(0)

    return df


def main():
    df = load_processed_data(PROCESSED_DIR / "player_data.csv")
    df = add_rolling_features(df)

    output_path = FEATURES_DIR / "features_master.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Saved master feature dataset to {output_path}")


if __name__ == "__main__":
    main()
