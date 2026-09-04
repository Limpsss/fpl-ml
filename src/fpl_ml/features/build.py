import pandas as pd
from pathlib import Path
from fpl_ml.config import PROCESSED_DIR

def load_processed_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    pass


def main():
    df = load_processed_data(PROCESSED_DIR / "player_stats.csv")
    df = df.sort_values(
        ["player_id", "season_start", "gameweek"]
    ).reset_index(drop=True)

    print(df.head())


if __name__ == "__main__":
    main()