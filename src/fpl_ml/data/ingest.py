import pandas as pd
from pathlib import Path
from fpl_ml.config import RAW_DIR, SEASONS


def get_gameweek_url(season: str, gameweek: int) -> str | None:
    if gameweek not in range(1, 39) or season not in SEASONS:
        return None
    return f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/gws/gw{gameweek}.csv"


def get_players_raw_url(season: str) -> str | None:
    if season not in SEASONS:
        return None
    return f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/players_raw.csv"


def _fetch_players_raw(season: str) -> pd.DataFrame:
    url = get_players_raw_url(season)
    if not url:
        raise ValueError(f"Invalid season requested: {season}")
    
    players_df = pd.read_csv(url)

    output_path = Path(f"{RAW_DIR}/{season}/players_raw.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    players_df.to_csv(output_path, index=False)

    return players_df


def _fetch_raw_gameweek_data(season: str, gameweek: int) -> pd.DataFrame | None:
    url = get_gameweek_url(season, gameweek)
    if not url:
        print(f"Invalid parameters: SEASON: {season}, GW: {gameweek}")
        return None

    try:
        try:
            gw_df = pd.read_csv(url, encoding="utf-8")
        except UnicodeDecodeError:
            gw_df = pd.read_csv(url, encoding="latin-1")
    except Exception as e:
        print(f"Skipping GW{gameweek} for {season} (Data unavailable or error: {e})")
        return None

    gw_df["season"] = season
    gw_df["gameweek"] = gameweek

    output_path = Path(f"{RAW_DIR}/{season}/gw{gameweek}.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gw_df.to_csv(output_path, index=False)

    return gw_df


def fetch_and_merge_season(season: str) -> pd.DataFrame | None:
    """Fetches all gameweeks + metadata for a season, merges them on element == id,

    attaches stable_player_id, and saves a consolidated merged_season.csv.
    """
    if season not in SEASONS:
        print(
            f"INCORRECT SEASON: {season}\nAVAILABLE SEASONS ARE: {SEASONS}"
        )
        return None

    print(f"--- Processing Season: {season} ---")

    # player metadata lookup table (contains 'id' and 'code' to identify players across seasons)
    players_raw_df = _fetch_players_raw(season)

    id_map = players_raw_df[
        ["id", "code", "first_name", "second_name", "web_name", "element_type"]
    ].rename(columns={"code": "stable_player_id", "element_type": "position_id"})

    # fetch all gameweeks for the season
    gameweeks = []
    for gw in range(1, 39):
        gw_df = _fetch_raw_gameweek_data(season, gw)
        if gw_df is not None and not gw_df.empty:
            gameweeks.append(gw_df)

    if not gameweeks:
        print(f"No gameweek data retrieved for season {season}.")
        return None

    season_df = pd.concat(gameweeks, ignore_index=True)

    # Drop exact copies
    rows_before = len(season_df)
    season_df = season_df.drop_duplicates(ignore_index=True)
    if len(season_df) < rows_before:
        print(f"Dropped {rows_before - len(season_df)} exact duplicate rows in season {season}")

    # Any remaining player-fixture duplicate has conflicting values and needs a manual look
    conflicting = season_df.duplicated(["element", "fixture"]).sum()
    assert conflicting == 0, (
        f"Data Integrity Error: Found {conflicting} rows in season {season} that repeat a "
        f"player-fixture with different values! Check the gw files."
    )

    # Merge on element == id to add stable_player_id and metadata
    merged_df = season_df.merge(
        id_map, left_on="element", right_on="id", how="left"
    )
    missing_ids = merged_df["stable_player_id"].isna().sum()
    assert missing_ids == 0, (
        f"Data Integrity Error: Found {missing_ids} rows in season {season} "
        f"without a stable_player_id! Check players_raw.csv mapping."
    )
    merged_df = merged_df.drop(columns=["element"])

    output_path = Path(f"{RAW_DIR}/{season}/merged_gameweeks.csv")
    merged_df.to_csv(output_path, index=False)

    print(f"Successfully processed {season}: {len(merged_df)} total rows saved to {output_path}\n")
    return merged_df


def ingest_main():
    for season in SEASONS:
        fetch_and_merge_season(season)
