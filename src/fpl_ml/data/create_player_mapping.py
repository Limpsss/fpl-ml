from pathlib import Path
import pandas as pd
from fpl_ml.config import RAW_DIR, REFERENCE_DIR


def load_player_mappings() -> pd.DataFrame:
    dfs = []

    for season_dir in sorted(RAW_DIR.iterdir()):
        if not season_dir.is_dir():
            continue

        player_file = season_dir / "player_idlist.csv"

        if not player_file.exists():
            continue

        df = pd.read_csv(player_file)

        df = df.rename(columns={"id": "source_player_id"})
        df["season"] = season_dir.name

        df["player_name"] = (
            df["first_name"].str.strip()
            + " "
            + df["second_name"].str.strip()
        )

        df["player_name_normalized"] = (
            df["player_name"]
            .str.lower()
            .str.strip()
        )
        
        dfs.append(df)
    
    return pd.concat(dfs, ignore_index=True)


def generate_stable_id(df: pd.DataFrame) -> pd.DataFrame:
    unique_players = (
        df["player_name_normalized"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    name_to_stable_id = {
        name: i + 1
        for i, name in enumerate(unique_players)
    }

    df["stable_player_id"] = (
        df["player_name_normalized"]
        .map(name_to_stable_id)
    )

    return (
        df
        .sort_values(["stable_player_id", "season"])
        .reset_index(drop=True)
    )


def main():
    df = load_player_mappings()
    df = generate_stable_id(df)

    output_path = REFERENCE_DIR / "player_mapping.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()