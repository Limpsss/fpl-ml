"""Understat player-match and team-match stats from xGTables season exports.

Each season's export (downloaded from xgtables.io) lives in
data/raw/<season>/xgtablesio/. Only four of its files are used:

- appearances.csv: one row per player-match, with Understat's xG, xA, xGChain and xGBuildup
- shots.csv: one row per shot, with xG, situation and body part
- fixtures.csv: match id, date, home and away team
- details/team-match-logs.csv: per team-match deep completions, PPDA and expected points

details/player-match-histories.csv has the same numbers as appearances.csv without
names, and the other files are season totals, so they are not read.

Output (Understat ids only; data/reference/*_id_map.csv links them to FPL and WhoScored):
- data/raw/<season>/understat_player_match_stats.csv
- data/raw/<season>/understat_team_match_stats.csv

Checked on 2017-18 against WhoScored (10,437 matched player-matches, exact): goals
100%, penalties 100%, direct free kick shots 99.97%, headed shots 99.6%, shots 99.2%,
shots on target 99.1%, shots in box 99.3%, key passes 98.9%, assists 99.99%.
Understat assists are Opta assists, not FPL's (FPL counted 906 vs 728 in 2017-18).
Understat minutes match FPL exactly only 64% of the time (96% within 3 minutes), so use
FPL's minutes.

Team xG is summed from shots rather than taken from team-match-logs: the logged team
xG differs from the shot total by more than 0.01 in 22% of 2017-18 team-matches.

xG caveats: Understat's xG is a different model from FPL's own expected_goals (Opta,
2022-23 on), and the xGTables README says archived seasons use a different Understat
model from the current one. Compare xG per goal across seasons before mixing them.

Usage:
    python -m fpl_ml.data.understat [season ...]
"""

import sys
from pathlib import Path

import pandas as pd

from fpl_ml.config import RAW_DIR, SEASONS

EXPORT_DIRNAME = "xgtablesio"
PLAYER_OUTPUT_FILENAME = "understat_player_match_stats.csv"
TEAM_OUTPUT_FILENAME = "understat_team_match_stats.csv"

SET_PIECE_SITUATIONS = {"FromCorner", "SetPiece", "DirectFreekick"}

PLAYER_STAT_COLUMNS = [
    "minutes", "goals", "own_goals", "shots", "key_passes", "assists",
    "xg", "xa", "xg_chain", "xg_buildup", "yellow_cards", "red_cards",
]
SHOT_XG_COLUMNS = ["npxg", "open_play_xg", "set_piece_xg", "penalty_xg", "headed_xg"]


def export_dir(season: str) -> Path:
    return RAW_DIR / season / EXPORT_DIRNAME


def load_fixtures(season: str) -> pd.DataFrame:
    """One row per match: understat_match_id, date, home_team, away_team (Understat names)."""
    fixtures = pd.read_csv(export_dir(season) / "fixtures.csv")
    return fixtures.rename(columns={"understat_id": "understat_match_id", "home": "home_team", "away": "away_team"})[
        ["understat_match_id", "date", "home_team", "away_team"]
    ]


def _player_shots(season: str) -> pd.DataFrame:
    """All shots except own goals (an own goal is listed as a shot by the defender)."""
    shots = pd.read_csv(export_dir(season) / "shots.csv")
    shots = shots[shots["result"] != "OwnGoal"]
    return shots.rename(columns={"understat_id": "understat_match_id", "player_id": "understat_player_id"})


def _shot_xg_per_player(shots: pd.DataFrame) -> pd.DataFrame:
    """xG split by situation and body part, summed per player-match."""
    xg = shots["understat_xg"]
    is_penalty = shots["situation"] == "Penalty"
    split = pd.DataFrame({
        "understat_match_id": shots["understat_match_id"],
        "understat_player_id": shots["understat_player_id"],
        "npxg": xg.where(~is_penalty, 0.0),
        "open_play_xg": xg.where(shots["situation"] == "OpenPlay", 0.0),
        "set_piece_xg": xg.where(shots["situation"].isin(SET_PIECE_SITUATIONS), 0.0),
        "penalty_xg": xg.where(is_penalty, 0.0),
        "headed_xg": xg.where(shots["shot_type"] == "Head", 0.0),
    })
    return split.groupby(["understat_match_id", "understat_player_id"]).sum().reset_index()


def build_player_stats(season: str, fixtures: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    appearances = pd.read_csv(export_dir(season) / "appearances.csv").rename(columns={
        "understat_id": "understat_match_id",
        "player_id": "understat_player_id",
        "team_id": "understat_team_id",
        "position": "understat_position",
        "yellow": "yellow_cards",
        "red": "red_cards",
    })
    appearances["was_home"] = appearances["side"] == "h"

    players = appearances.merge(fixtures, on="understat_match_id", how="left", validate="many_to_one")
    players["team"] = players["home_team"].where(players["was_home"], players["away_team"])
    players = players.merge(
        _shot_xg_per_player(shots), on=["understat_match_id", "understat_player_id"], how="left", validate="one_to_one"
    )

    players[SHOT_XG_COLUMNS] = players[SHOT_XG_COLUMNS].fillna(0.0)  # players without a shot have 0 xG

    columns = [
        "understat_match_id", "date", "home_team", "away_team",
        "understat_player_id", "player", "understat_team_id", "team", "was_home", "understat_position",
    ] + PLAYER_STAT_COLUMNS + SHOT_XG_COLUMNS
    return players[columns].assign(season=season)


def build_team_stats(season: str, fixtures: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    logs = pd.read_csv(export_dir(season) / "details" / "team-match-logs.csv").rename(columns={
        "understat_id": "understat_match_id", "club": "team", "scored": "goals_for", "missed": "goals_against",
    })
    logs["was_home"] = logs["side"] == "h"

    # team xG from its players' shots, so team and player figures always add up
    shots = shots.assign(
        was_home=shots["side"] == "h",
        npxg=shots["understat_xg"].where(shots["situation"] != "Penalty", 0.0),
    )
    shot_totals = shots.groupby(["understat_match_id", "was_home"]).agg(
        shots=("understat_xg", "size"), xg=("understat_xg", "sum"), npxg=("npxg", "sum")
    )
    teams = logs.merge(shot_totals, left_on=["understat_match_id", "was_home"], right_index=True, how="left")
    teams[["shots", "xg", "npxg"]] = teams[["shots", "xg", "npxg"]].fillna(0)
    teams["shots"] = teams["shots"].astype(int)

    # the opponent's attacking numbers are this team's numbers against
    opponent = teams[["understat_match_id", "was_home", "shots", "xg", "npxg"]].rename(
        columns={"shots": "shots_against", "xg": "xga", "npxg": "npxga"}
    )
    opponent["was_home"] = ~opponent["was_home"]
    teams = teams.merge(opponent, on=["understat_match_id", "was_home"], how="left", validate="one_to_one")

    # PPDA: opponent passes allowed per defensive action
    teams["ppda"] = teams["ppda_att"] / teams["ppda_def"]
    teams["ppda_allowed"] = teams["ppda_allowed_att"] / teams["ppda_allowed_def"]

    teams = teams.merge(fixtures[["understat_match_id", "home_team", "away_team"]], on="understat_match_id", how="left")
    columns = [
        "understat_match_id", "date", "home_team", "away_team", "team", "was_home",
        "goals_for", "goals_against", "shots", "shots_against", "xg", "xga", "npxg", "npxga",
        "xpts", "deep", "deep_allowed", "ppda", "ppda_allowed",
    ]
    return teams[columns].assign(season=season)


def build_season(season: str) -> pd.DataFrame | None:
    """Build and save one season's player and team files. Returns the player stats."""
    if not export_dir(season).is_dir():
        print(f"{season}: no {EXPORT_DIRNAME} export, skipped")
        return None

    fixtures = load_fixtures(season)
    shots = _player_shots(season)
    players = build_player_stats(season, fixtures, shots)
    teams = build_team_stats(season, fixtures, shots)

    for frame, filename in [(players, PLAYER_OUTPUT_FILENAME), (teams, TEAM_OUTPUT_FILENAME)]:
        output_path = RAW_DIR / season / filename
        frame.to_csv(output_path, index=False)
        print(f"Saved {len(frame)} rows to {output_path}")
    return players


def build_understat_stats(seasons: list[str] = SEASONS) -> None:
    built_seasons = [players for season in seasons if (players := build_season(season)) is not None]
    if not built_seasons:
        raise FileNotFoundError(f"No {EXPORT_DIRNAME} exports found under {RAW_DIR}/<season>/")


def main(arguments: list[str]) -> None:
    build_understat_stats(arguments or SEASONS)


if __name__ == "__main__":
    main(sys.argv[1:])
