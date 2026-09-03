import pandas as pd
from pathlib import Path
from fpl_ml.config import RAW_DIR, PROCESSED_DIR


def load_raw_data(raw_dir: Path) -> pd.DataFrame:
    player_match_stats_files = sorted(raw_dir.glob("GW*/playermatchstats.csv"))

    dfs = []

    for file in files:
        df = pd.read_csv(file)
        gameweek = int(file.parent.name.replace("GW", ""))
        season = file.parent.parent.name
        df["gameweek"] = gameweek
        df["season"] = season
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    pass


def main():
    seasons = ["2024-2025"]
    for season in seasons:
        df = load_raw_data(RAW_DIR / season)

        output_path = PROCESSED_DIR / "player_gameweeks.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_path, index=False)

        print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()