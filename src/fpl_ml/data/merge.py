"""Merges the fpl-data release into one table: one row per FPL player-fixture.

FPL is the base, so every FPL row is kept, including the ones with 0 minutes. Each
source is joined through the release's id maps, never by name:

    FPL row --(season, fixture)--> game_id_map --> whoscored_game_id, understat_match_id
            --(stable_player_id)--> player_id_map --> whoscored_player_id, understat_player_id

Only the columns listed in column_map.py are kept. WhoScored and Understat columns get
a `whoscored_` / `understat_` prefix, and Understat team-match columns `understat_team_`.

Missing values follow one rule: 0 means "didn't happen", NaN means "not measured".
- A player with 0 FPL minutes in a game the source covers did nothing in it, so their
  counts are 0 (the sources only list players who came on).
- A game the source lacks (Understat before 2017-18, the 4 games WhoScored never had)
  stays NaN, and so does a player who played but has no row in the source.

    python -m fpl_ml.data.merge
"""

import pandas as pd

from fpl_ml.config import DATA_RELEASE, PROCESSED_DIR
from fpl_ml.data import column_map as cm
from fpl_ml.data.download import load_table

OUTPUT_PATH = PROCESSED_DIR / "player_data.parquet"

# counts that are 0 for a player who didn't play; the other source columns stay NaN
WHOSCORED_COUNTS = (cm.WHOSCORED_DEFENDING + cm.WHOSCORED_SHOOTING + cm.WHOSCORED_CREATING
                    + cm.WHOSCORED_SET_PIECES + cm.WHOSCORED_INVOLVEMENT)
WHOSCORED_FLAGS = ["started", "captain", "man_of_the_match"]  # False for a player who didn't play


def select_fpl(fpl: pd.DataFrame) -> pd.DataFrame:
    # TODO: look into this 'id' and 'id_y'
    # 2016-17 to 2018-19 hold the season-local player id in id_y (a leftover of the
    # old ingest merge); later seasons in id
    fpl = fpl.assign(id=fpl["id"].fillna(fpl["id_y"]).astype("Int64"))
    # columns FPL started later (expected_*, starts, defensive_contribution) become NaN
    return fpl.reindex(columns=cm.FPL_COLUMNS)


def add_game_ids(fpl: pd.DataFrame, game_map: pd.DataFrame) -> pd.DataFrame:
    """Source game ids, plus team and opponent names (WhoScored's) for every season."""
    games = game_map.rename(columns={"fpl_fixture": "fixture", "kickoff_time": "game_kickoff_time"})
    games = games.dropna(subset=["fixture"]).astype({"fixture": "int64"})
    merged = fpl.merge(games.drop(columns="game_kickoff_time"), on=["season", "fixture"], how="left",
                       validate="many_to_one")
    merged["team"] = merged["home_team"].where(merged["was_home"], merged["away_team"])
    merged["opponent"] = merged["away_team"].where(merged["was_home"], merged["home_team"])
    return merged.drop(columns=["home_team", "away_team"])


def add_player_ids(fpl: pd.DataFrame, player_map: pd.DataFrame) -> pd.DataFrame:
    ids = player_map.dropna(subset=["stable_player_id"])[["stable_player_id", "whoscored_player_id", "understat_player_id"]]
    return fpl.merge(ids.astype({"stable_player_id": "int64"}), on="stable_player_id", how="left",
                     validate="many_to_one")


def join_source(base: pd.DataFrame, source: pd.DataFrame, keys: list[str], columns: list[str], prefix: str,
                counts: list[str], flags: list[str]) -> pd.DataFrame:
    """Left-join one source's player-match rows onto the base and apply the 0/NaN rule."""
    stats = [column for column in columns if column not in keys]
    renames = cm.prefixed(stats, prefix)
    merged = base.merge(source[keys + stats].rename(columns=renames), on=keys, how="left", validate="many_to_one")

    game_id = keys[0]
    did_not_play = merged[game_id].notna() & (merged["minutes"] == 0)
    count_columns = [renames[column] for column in counts]
    merged.loc[did_not_play, count_columns] = merged.loc[did_not_play, count_columns].fillna(0)
    for flag in (renames[column] for column in flags):
        merged[flag] = merged[flag].astype("boolean")
        merged.loc[did_not_play, flag] = merged.loc[did_not_play, flag].fillna(False)
    return merged


def add_understat_team(base: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """The player's team's Understat numbers in that game (xga etc. are the opponent's attack)."""
    keys = ["understat_match_id", "was_home"]
    team_stats = teams[keys + cm.UNDERSTAT_TEAM].rename(columns=cm.prefixed(cm.UNDERSTAT_TEAM, "understat_team_"))
    return base.merge(team_stats, on=keys, how="left", validate="many_to_one")


def sort_df(df: pd.DataFrame) -> pd.DataFrame:
    df["season_start"] = df["season"].str[:4].astype(int)
    return df.sort_values(["stable_player_id", "season_start", "gameweek"]).reset_index(drop=True)


def report(df: pd.DataFrame) -> None:
    """Share of FPL appearances (minutes > 0) that found their row in each source, per season."""
    played = df[df["minutes"] > 0]
    found = pd.DataFrame({
        "whoscored": played["whoscored_rating"].notna() | played["whoscored_touches"].notna(),
        "understat": played["understat_xg"].notna(),
    }).groupby(played["season"]).mean()
    print("Share of FPL appearances with a row in each source:")
    print(found.round(4).to_string())


def merge(release: str = DATA_RELEASE) -> pd.DataFrame:
    fpl = select_fpl(load_table("fpl_player_match", release))
    rows = len(fpl)

    merged = add_game_ids(fpl, load_table("game_id_map", release))
    merged = add_player_ids(merged, load_table("player_id_map", release))
    merged = join_source(merged, load_table("whoscored_player_match", release),
                         keys=cm.WHOSCORED_KEYS, columns=cm.WHOSCORED_COLUMNS, prefix="whoscored_",
                         counts=WHOSCORED_COUNTS, flags=WHOSCORED_FLAGS)
    merged = join_source(merged, load_table("understat_player_match", release),
                         keys=cm.UNDERSTAT_PLAYER_KEYS, columns=cm.UNDERSTAT_PLAYER_COLUMNS, prefix="understat_",
                         counts=cm.UNDERSTAT_PLAYER, flags=[])
    merged = add_understat_team(merged, load_table("understat_team_match", release))

    if len(merged) != rows:
        raise ValueError(f"Merge changed the row count from {rows} to {len(merged)}; a join key is duplicated")
    merged = sort_df(merged)
    report(merged)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {len(merged)} rows, {merged.shape[1]} columns to {OUTPUT_PATH}")
    return merged


if __name__ == "__main__":
    merge()
