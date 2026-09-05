import pandas as pd
from pathlib import Path
from fpl_ml.config import PROCESSED_DIR, FEATURES_DIR

def load_processed_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(
        ["stable_player_id", "season_start", "gameweek"]
    ).reset_index(drop=True)

    grouped = df.groupby("stable_player_id")

    # Rolling 3 & 5 Gameweek Averages, shift(1) to avoid target leakage
    for window in [3, 5]:
        df[f"rolling_xG_{window}"] = grouped["expected_goals"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"rolling_xA_{window}"] = grouped["expected_assists"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"rolling_points_{window}"] = grouped["total_points"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"rolling_minutes_{window}"] = grouped["minutes"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )

    # Fill any NaNs generated at the start of a players history with 0
    rolling_cols = [c for c in df.columns if c.startswith("rolling_")]
    df[rolling_cols] = df[rolling_cols].fillna(0)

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