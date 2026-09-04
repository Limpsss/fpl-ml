import pandas as pd
from pathlib import Path
from fpl_ml.config import RAW_DIR, SEASONS


def fetch_data_by_season(season: str):
    if season not in SEASONS:
        print(f"INCORRECT SEASON OR GAMEWEEK. GIVEN ARGS: SEASON: {season}" + 
              f"\nAVAILABLE SEASONS ARE: {SEASONS}")
        return None

    for gw in range(1, 39):
        fetch_data_by_gameweek(season, gw)

    df = pd.read_csv(f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/player_idlist.csv")
    output_path = Path(f"{RAW_DIR}/{season}/player_idlist.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Successfully saved to {RAW_DIR}/{season}/player_idlist.csv")

def fetch_data_by_gameweek(season: str, gameweek: int):
    url = get_url(season, gameweek)
    if not url:
        print(f"INCORRECT SEASON OR GAMEWEEK. GIVEN ARGS: SEASON: {season}, GW:{gameweek} " + 
              f"\nAVAILABLE SEASONS ARE: {SEASONS}" + 
              "\nAVAILABLE GAMEWEEKS ARE: 1-38")
        return

    df = pd.read_csv(url)

    output_path = Path(f"{RAW_DIR}/{season}/gw{gameweek}.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Successfully saved to {RAW_DIR}/{season}/gw{gameweek}.csv")


def get_url(season: str, gw: int) -> str | None:
    if gw not in range(1, 39):
        return None
    if season not in SEASONS:
        return None
    return f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/gws/gw{gw}.csv"


def main():
    fetch_data_by_season("2024-25")
    return


if __name__ == "__main__":
    main()