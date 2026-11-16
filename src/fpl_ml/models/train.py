from fpl_ml.config import FEATURES_DIR
from fpl_ml.models.common.load_split_data import load_and_split_data
from fpl_ml.models.train_baseline import train_points_model


def main() -> dict[str, object]:
    """Train and evaluate the current models using one shared time split."""
    train_df, test_df = load_and_split_data(
        feature_file_path=FEATURES_DIR / "features_master.parquet",
    )

    train_seasons = sorted(train_df["season"].dropna().unique().tolist())
    test_seasons = sorted(test_df["season"].dropna().unique().tolist())
    print(
        f"Shared data split: {len(train_df)} training rows "
        f"({train_seasons}), {len(test_df)} test rows ({test_seasons})"
    )

    # All trainers receive the same row split.
    # Each trainer chooses its own feature columns and target
    results = {
        "points": train_points_model(train_df, test_df),
    }
    return results


if __name__ == "__main__":
    main()
