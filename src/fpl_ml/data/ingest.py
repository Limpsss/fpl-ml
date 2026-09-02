import pandas as pd
from pathlib import Path

def fetch_fpl_data(season, gameweek):
    """Fetches player match stats for a gameweek in a season.
        
    Args:
        season (str): eg. 2025-2026
        gameweek (int): gameweek number
    """

    url = get_url(season, gameweek)
    if not url:
        print(f"INCORRECT SEASON OR GAMEWEEK. GIVEN ARGS: SEASON: {season}, GW:{gameweek} " + 
              "\nAVAILABLE SEASONS ARE: [2024-2025, 2025-2026, 2026-2027]" + 
              "\nAVAILABLE GAMEWEEKS ARE: 1-38")
        return
    df = pd.read_csv(url)

    output_path = Path(f"data/raw/{season}/GW{gameweek}/playermatchstats.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"Successfully saved to data/raw/{season}/GW{gameweek}/playermatchstats.csv")

def get_url(season, gameweek):
    if gameweek not in range(1, 39):
        return None
    if season == "2024-2025":
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/{season}/playermatchstats/GW{gameweek}/playermatchstats.csv"
    elif season == "2025-2026" or season == "2026-2027":
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/{season}/By Gameweek/GW{gameweek}/playermatchstats.csv"
    else:
        url = None
    return url
