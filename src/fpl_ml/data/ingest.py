import pandas as pd
from pathlib import Path
from fpl_ml.config import RAW_DIR


def fetch_data_by_gameweek(season: str, gameweek: int, filename: str):
    url = get_url(season, gameweek, filename)
    if not url:
        print(f"INCORRECT SEASON OR GAMEWEEK. GIVEN ARGS: SEASON: {season}, GW:{gameweek} " + 
              "\nAVAILABLE SEASONS ARE: [2024-2025, 2025-2026, 2026-2027]" + 
              "\nAVAILABLE GAMEWEEKS ARE: 1-38")
        return
    
    df = pd.read_csv(url)

    output_path = Path(f"{RAW_DIR}{season}/GW{gameweek}/{filename}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Successfully saved to {RAW_DIR}/{season}/GW{gameweek}/{filename}")


def get_url(season: str, gameweek: int, filename: str) -> str | None:
    if gameweek not in range(1, 39):
        return None
    if season == "2024-2025":
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/{season}/{filename}/GW{gameweek}/{filename}"
    elif season == "2025-2026" or season == "2026-2027":
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/{season}/By%20Gameweek/GW{gameweek}/{filename}"
    else:
        url = None
    return url


def fetch_data_by_season(season: str, filename: str):
    if season == "2024-2025":
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/{season}/{filename[0:-4]}/{filename}"
    elif season == "2025-2026" or season == "2026-2027":
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/{season}/{filename}"
    else:
        print("failed to save data, wrong input prob")
        return

    df = pd.read_csv(url)

    output_path = Path(f"{RAW_DIR}/{season}/{filename}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Successfully saved to {RAW_DIR}/{season}/{filename}")
    

def main():
    #fetch_data_by_season("2024-2025", "playermatchstats.csv")
    return


if __name__ == "__main__":
    # playerstats
    # playermatchstats
    # players

    # playerstats in season 24/25 is merged into a single csv for entire season
    # playerstats for 25/26, 26/27 are distributed in every gameweek
    main()