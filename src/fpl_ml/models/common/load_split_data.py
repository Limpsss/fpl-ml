from pathlib import Path

import pandas as pd


def load_and_split_data(
    feature_file_path: Path,
    test_season_start: int = 2025,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the feature table and make one chronological train/test split.

    Returns full DataFrames and each model choose its own feature columns and target
    while sharing the same train and test rows.
    """
    df = pd.read_parquet(feature_file_path)
    if "season_start" not in df.columns:
        raise ValueError("Feature data must contain a 'season_start' column")

    train_mask = df["season_start"] < test_season_start
    test_mask = df["season_start"] == test_season_start

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    if train_df.empty:
        raise ValueError(
            f"No training rows found before season_start={test_season_start}"
        )
    if test_df.empty:
        raise ValueError(
            f"No test rows found for season_start={test_season_start}"
        )

    return train_df, test_df
