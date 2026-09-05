import pandas as pd
from pathlib import Path
from fpl_ml.config import RAW_DIR, PROCESSED_DIR


def load_raw_data_and_concat(raw_dir: Path) -> pd.DataFrame:
    """
        Finds all merged_gameweeks.csv files across season folders in raw_dir,
        returns a single concatenated DataFrame.
    """
    files = list(raw_dir.rglob("merged_gameweeks.csv"))
    if not files:
        raise FileNotFoundError(
            f"No 'merged_gameweeks.csv' files found in {raw_dir}"
        )
    
    df_list = [pd.read_csv(f) for f in files]
    df_concat = pd.concat(df_list, ignore_index=True)

    return df_concat


def sort_df(df: pd.DataFrame) -> pd.DataFrame:
    df["season_start"] = (
        df["season"].str[:4].astype(int)
    )

    df_sorted = df.sort_values(
        ["stable_player_id", "season_start", "gameweek"]
    ).reset_index(drop=True)

    return df_sorted


def preprocess_and_save_data():
    df = load_raw_data_and_concat(RAW_DIR)
    
    output_path = PROCESSED_DIR / "player_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_sorted = sort_df(df)
    df_sorted.to_csv(output_path, index=False)

    print(f"Saved {len(df_sorted)} rows to {output_path}")


def main():
    preprocess_and_save_data()


if __name__ == "__main__":
    main()