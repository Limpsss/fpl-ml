"""ID maps linking FPL, WhoScored and Understat games and players.

No source holds another source's ids, so the links are built here once and saved to
data/reference/. Merges then join on ids and never touch names.

Games (game_id_map.csv): every source is put in WhoScored's team names and joined on
(season, home team, away team), since each pairing happens once per season. FPL team
ids are named with vaastav's team lists, saved to fpl_teams.csv.

Players (player_id_map.csv): within the same team in the same game, a WhoScored player
and another source's player are the same person when they keep showing up together
with the same stats. Every source keeps its ids across seasons, so all seasons are
pooled and each player is judged on their whole career. For each candidate pair:
    together = games where both appear / games where either of them appears
(1.0 = always together). Ties (two teammates who only ever played the same games) are broken by how often their
stats agree, then by surname. Pairs are taken best first, each player once. Pairs that
could still be swapped are printed; fix those in player_id_overrides.csv.

Usage:
    python -m fpl_ml.data.id_mapping
"""

import unicodedata

import pandas as pd

from fpl_ml.config import RAW_DIR, REFERENCE_DIR, SEASONS, UNDERSTAT_TO_WHOSCORED_TEAM, WHOSCORED_TO_FPL_TEAM
from fpl_ml.data import understat

GAME_MAP_PATH = REFERENCE_DIR / "game_id_map.csv"
PLAYER_MAP_PATH = REFERENCE_DIR / "player_id_map.csv"
OVERRIDES_PATH = REFERENCE_DIR / "player_id_overrides.csv"
FPL_TEAMS_PATH = REFERENCE_DIR / "fpl_teams.csv"
# same as whoscored.OUTPUT_FILENAME; not imported, since whoscored.py loads soccerdata
WHOSCORED_FILENAME = "whoscored_player_match_stats.csv"
VAASTAV_DATA_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"

GAME_KEY = ["home_team", "away_team"]
TEAM_MATCH_KEY = ["season"] + GAME_KEY + ["was_home"]
MIN_TOGETHER = 0.5  # a pair must share at least half of the games either of them played
# (other source's column, WhoScored column). FPL tackles are left out: in 2016-19 FPL
# counted only 38-62% of the tackles WhoScored counts.
FPL_STATS = [("goals_scored", "goals"), ("key_passes", "key_passes")]
UNDERSTAT_STATS = [("understat_position", "whoscored_position"), ("goals", "goals"), ("shots", "shots"),
                   ("key_passes", "key_passes")]
FPL_TO_WHOSCORED_TEAM = {fpl: whoscored for whoscored, fpl in WHOSCORED_TO_FPL_TEAM.items()}


# ---------------------------------------------------------------- loading

def load_fpl_teams() -> pd.DataFrame:
    """season, fpl_team_id, team (WhoScored name). Downloaded once from vaastav."""
    if not FPL_TEAMS_PATH.exists() or set(SEASONS) - set(pd.read_csv(FPL_TEAMS_PATH)["season"]):
        teams = pd.read_csv(f"{VAASTAV_DATA_URL}/master_team_list.csv")
        # the master list stops at 2023-24; later seasons have their own teams.csv
        newer = [
            pd.read_csv(f"{VAASTAV_DATA_URL}/{season}/teams.csv")[["id", "name"]]
            .set_axis(["team", "team_name"], axis=1).assign(season=season)
            for season in SEASONS if season not in set(teams["season"])
        ]
        teams = pd.concat([teams, *newer], ignore_index=True)[["season", "team", "team_name"]]
        FPL_TEAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        teams.to_csv(FPL_TEAMS_PATH, index=False)

    teams = pd.read_csv(FPL_TEAMS_PATH).rename(columns={"team": "fpl_team_id"})
    teams["team"] = teams["team_name"].replace(FPL_TO_WHOSCORED_TEAM)
    return teams[["season", "fpl_team_id", "team"]]


def load_whoscored(season: str) -> pd.DataFrame | None:
    path = RAW_DIR / season / WHOSCORED_FILENAME
    return pd.read_csv(path) if path.exists() else None


def load_fpl(season: str) -> pd.DataFrame:
    fpl = pd.read_csv(RAW_DIR / season / "merged_gameweeks.csv")
    return fpl.drop_duplicates(["stable_player_id", "fixture"])


def load_understat(season: str) -> pd.DataFrame | None:
    path = RAW_DIR / season / understat.PLAYER_OUTPUT_FILENAME
    if not path.exists():
        return None
    players = pd.read_csv(path)
    players[GAME_KEY] = players[GAME_KEY].replace(UNDERSTAT_TO_WHOSCORED_TEAM)
    return players


# ---------------------------------------------------------------- games

def fpl_games(season: str, fpl: pd.DataFrame, fpl_teams: pd.DataFrame) -> pd.DataFrame:
    """One row per FPL fixture with home and away team in WhoScored names."""
    team_names = fpl_teams[fpl_teams["season"] == season].set_index("fpl_team_id")["team"]
    games = fpl.groupby("fixture")["kickoff_time"].first().to_frame("fpl_kickoff_time")
    # a home player's opponent is the away team, and the other way round
    games["away_team"] = fpl[fpl["was_home"]].groupby("fixture")["opponent_team"].first().map(team_names)
    games["home_team"] = fpl[~fpl["was_home"]].groupby("fixture")["opponent_team"].first().map(team_names)
    return games.rename_axis("fpl_fixture").reset_index()


def build_game_map(season: str, whoscored: pd.DataFrame, fpl: pd.DataFrame, fpl_teams: pd.DataFrame) -> pd.DataFrame:
    """One row per game, with each source's game id (empty where a source lacks the game)."""
    games = whoscored.drop_duplicates("whoscored_game_id")[["whoscored_game_id", "kickoff_time"] + GAME_KEY]
    games = games.merge(fpl_games(season, fpl, fpl_teams), on=GAME_KEY, how="outer", validate="one_to_one")
    # kickoff in UTC: WhoScored's (UK local time) when it has the game, else FPL's
    whoscored_kickoff = pd.to_datetime(games["kickoff_time"]).dt.tz_localize("Europe/London").dt.tz_convert("UTC")
    games["kickoff_time"] = whoscored_kickoff.fillna(pd.to_datetime(games["fpl_kickoff_time"], utc=True))
    understat_players = load_understat(season)
    if understat_players is not None:
        understat_games = understat_players.drop_duplicates("understat_match_id")[["understat_match_id"] + GAME_KEY]
        games = games.merge(understat_games, on=GAME_KEY, how="outer", validate="one_to_one")
    else:
        games["understat_match_id"] = pd.NA

    unknown_teams = set(games[GAME_KEY].stack()) - set(whoscored["team"])
    if games[GAME_KEY].isna().any().any() or unknown_teams:
        raise ValueError(
            f"{season}: team names {sorted(map(str, unknown_teams))} are not WhoScored names; "
            "add them to WHOSCORED_TO_FPL_TEAM or UNDERSTAT_TO_WHOSCORED_TEAM in config.py"
        )

    id_columns = ["whoscored_game_id", "fpl_fixture", "understat_match_id"]
    print(f"{season}: {len(games)} games; missing per source: {games[id_columns].isna().sum().to_dict()}")
    games[id_columns] = games[id_columns].astype("Int64")
    columns = ["season", "kickoff_time"] + GAME_KEY + id_columns
    return games.assign(season=season)[columns].sort_values("kickoff_time", ignore_index=True)


# ---------------------------------------------------------------- players

def _plain(name: str) -> str:
    """Lowercase, without accents."""
    return unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()


def pair_players(whoscored: pd.DataFrame, other: pd.DataFrame, other_id: str, other_name: str,
                 stats: list[tuple[str, str]]) -> pd.DataFrame:
    """Pair WhoScored players with another source's players (one row per player-match each).

    Both frames hold every season, so a player is judged on all of their appearances.
    Pairs are ranked by:
    1. shared games / games either player appears in (1.0 = always together)
    2. share of shared games with equal stats (a stat the other source lacks is skipped)
    3. WhoScored surname appearing in the other source's name
    """
    whoscored = whoscored[TEAM_MATCH_KEY + ["whoscored_player_id", "player"] + [ws for _, ws in stats]]
    other = other[TEAM_MATCH_KEY + [other_id, other_name] + [column for column, _ in stats]]
    other = other.rename(columns={column: f"other_{column}" for column, _ in stats})
    candidates = whoscored.merge(other, on=TEAM_MATCH_KEY)
    candidates["stats_equal"] = pd.concat(
        [candidates[f"other_{column}"].isna() | (candidates[f"other_{column}"] == candidates[ws_column])
         for column, ws_column in stats], axis=1,
    ).all(axis=1)

    pairs = candidates.groupby(["whoscored_player_id", other_id]).agg(
        shared=("stats_equal", "size"), stats_agreement=("stats_equal", "mean"),
        whoscored_name=("player", "last"), other_name=(other_name, "last"),
    ).reset_index()
    either = (pairs["whoscored_player_id"].map(whoscored["whoscored_player_id"].value_counts())
              + pairs[other_id].map(other[other_id].value_counts()) - pairs["shared"])
    pairs["together"] = pairs["shared"] / either
    pairs["same_surname"] = [_plain(ws_name).split()[-1] in _plain(name)
                             for ws_name, name in zip(pairs["whoscored_name"], pairs["other_name"])]
    ranking = ["together", "stats_agreement", "same_surname"]
    pairs = pairs[pairs["together"] >= MIN_TOGETHER].sort_values(ranking, ascending=False)

    kept, used_whoscored, used_other = [], set(), set()
    for index, whoscored_player, other_player in zip(pairs.index, pairs["whoscored_player_id"], pairs[other_id]):
        if whoscored_player not in used_whoscored and other_player not in used_other:
            kept.append(index)
            used_whoscored.add(whoscored_player)
            used_other.add(other_player)

    # two kept pairs are a coin flip when swapping their partners ranks exactly the same
    rank_of = dict(zip(zip(pairs["whoscored_player_id"], pairs[other_id]), pairs[ranking].itertuples(index=False)))
    for rank, group in pairs.loc[kept].groupby(ranking):
        group_pairs = list(zip(group["whoscored_player_id"], group[other_id], group["whoscored_name"]))
        for position, (first_player, first_partner, first_name) in enumerate(group_pairs):
            for second_player, second_partner, second_name in group_pairs[position + 1:]:
                if rank_of.get((first_player, second_partner)) == rank_of.get((second_player, first_partner)) == rank:
                    print(f"    coin flip, check: {first_name} -> {other_id} {first_partner}, "
                          f"{second_name} -> {other_id} {second_partner}")
    return pairs.loc[kept, ["whoscored_player_id", other_id]]


def _in_games_of_both(frame: pd.DataFrame, games: pd.DataFrame, other_game_id: str) -> pd.DataFrame:
    # a game one source lacks (e.g. FPL 2019-20 after the March 2020 break) would count against every pair
    shared = games.dropna(subset=["whoscored_game_id", other_game_id])[["season"] + GAME_KEY]
    return frame.merge(shared, on=["season"] + GAME_KEY)


def _apply_overrides(player_map: pd.DataFrame) -> pd.DataFrame:
    """Overrides replace whatever the pairing found for the ids they name."""
    if not OVERRIDES_PATH.exists():
        pd.DataFrame(columns=["whoscored_player_id", "stable_player_id", "understat_player_id", "note"]).to_csv(
            OVERRIDES_PATH, index=False
        )
    for override in pd.read_csv(OVERRIDES_PATH).itertuples():
        for other_id in ["stable_player_id", "understat_player_id"]:
            value = getattr(override, other_id)
            if pd.notna(value):
                player_map.loc[player_map[other_id] == value, other_id] = pd.NA  # unlink it from anyone else
                player_map.loc[player_map["whoscored_player_id"] == override.whoscored_player_id, other_id] = value
    return player_map


def build_player_map(games: pd.DataFrame, whoscored: pd.DataFrame, fpl: pd.DataFrame,
                     understat_players: pd.DataFrame | None) -> pd.DataFrame:
    """One row per WhoScored player with the paired FPL and Understat ids, from all seasons at once."""
    fixture_teams = games.dropna(subset=["fpl_fixture"]).set_index(["season", "fpl_fixture"])[GAME_KEY]
    fpl_played = fpl[fpl["minutes"] > 0].join(fixture_teams, on=["season", "fixture"])
    fpl_played["fpl_name"] = fpl_played["first_name"] + " " + fpl_played["second_name"]

    player_map = whoscored.sort_values("season").groupby("whoscored_player_id").agg(
        whoscored_name=("player", "last"), first_season=("season", "min"), last_season=("season", "max")
    ).reset_index()

    sources = [("FPL", fpl_played, "fpl_fixture", "stable_player_id", "fpl_name", FPL_STATS)]
    if understat_players is not None:
        sources.append(("Understat", understat_players.rename(columns={"player": "understat_name"}),
                        "understat_match_id", "understat_player_id", "understat_name", UNDERSTAT_STATS))
    else:
        player_map[["understat_player_id", "understat_name"]] = pd.NA

    for source, other, other_game_id, other_id, name_column, stats in sources:
        whoscored_shared = _in_games_of_both(whoscored, games, other_game_id)
        other_shared = _in_games_of_both(other, games, "whoscored_game_id")
        pairs = pair_players(whoscored_shared, other_shared, other_id, name_column,
                             [stat for stat in stats if stat[0] in other_shared])
        print(f"{source}: {len(pairs)} players paired; unpaired: "
              f"{whoscored_shared['whoscored_player_id'].nunique() - len(pairs)} WhoScored, "
              f"{other_shared[other_id].nunique() - len(pairs)} {source}")
        names = other.sort_values("season").groupby(other_id)[name_column].last()
        player_map = player_map.merge(pairs.assign(**{name_column: pairs[other_id].map(names)}),
                                      on="whoscored_player_id", how="left")

    id_columns = ["stable_player_id", "understat_player_id"]
    player_map[id_columns] = player_map[id_columns].astype("Int64")
    player_map = _apply_overrides(player_map)
    return player_map[["whoscored_player_id"] + id_columns + ["whoscored_name", "fpl_name", "understat_name",
                                                              "first_season", "last_season"]]


def build_id_maps(seasons: list[str] = SEASONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and save the game and player id maps for every season with WhoScored data."""
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    fpl_teams = load_fpl_teams()
    games, whoscored, fpl, understat_players = [], [], [], []
    for season in seasons:
        season_whoscored = load_whoscored(season)
        if season_whoscored is None:
            print(f"{season}: no WhoScored stats, skipped")
            continue
        season_fpl = load_fpl(season)
        games.append(build_game_map(season, season_whoscored, season_fpl, fpl_teams))
        whoscored.append(season_whoscored)
        fpl.append(season_fpl)
        if (season_understat := load_understat(season)) is not None:
            understat_players.append(season_understat)

    game_map = pd.concat(games, ignore_index=True)
    player_map = build_player_map(
        game_map, pd.concat(whoscored, ignore_index=True), pd.concat(fpl, ignore_index=True),
        pd.concat(understat_players, ignore_index=True) if understat_players else None,
    )
    game_map.to_csv(GAME_MAP_PATH, index=False)
    player_map.to_csv(PLAYER_MAP_PATH, index=False)
    print(f"Saved {len(game_map)} games to {GAME_MAP_PATH} and {len(player_map)} players to {PLAYER_MAP_PATH}")
    return game_map, player_map


if __name__ == "__main__":
    build_id_maps()
