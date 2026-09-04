import pandas as pd
from pathlib import Path
from fpl_ml.config import RAW_DIR, PROCESSED_DIR, SEASONS


def load_raw_data(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("gw*.csv"))
    if files == []:
        return None
    
    dfs = []
    for file in files:
        df = pd.read_csv(file)
        gameweek = int(file.name.replace("gw", "").replace(".csv", ""))
        season = file.parent.name
        df["gameweek"] = gameweek
        df["season"] = season
        df = df.rename(columns={"element": "player_id"})
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    pass


def sort_df(df: pd.DataFrame) -> pd.DataFrame:
    df["gameweek"] = df["gameweek"].astype(int)

    df["season_start"] = (
        df["season"].str[:4].astype(int)
    )

    df_sorted = df.sort_values(
        ["player_id", "season_start", "gameweek"]
    ).reset_index(drop=True)

    return df_sorted


def save_processed_data():
    dfs = []
    for season in SEASONS:
        df = load_raw_data(RAW_DIR / season)
        if df is None:
            continue

        # do preprocessing here
        
        dfs.append(df)

    dfs_concat = pd.concat(dfs, ignore_index=True)
    df_sorted = sort_df(dfs_concat)

    output_path = PROCESSED_DIR / "player_stats.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_sorted.to_csv(output_path, index=False)

    print(f"Saved {len(df_sorted)} rows to {output_path}")


def main():
    save_processed_data()


if __name__ == "__main__":
    main()