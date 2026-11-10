"""WhoScored match events: scrape into soccerdata's cache, then aggregate per player-match.

Two separate steps:

1. ``scrape_events`` drives Chrome through soccerdata and only fills the cache
   (~/soccerdata/data/WhoScored/events/<league>_<season>/<game_id>.json).
   Cached games are never re-downloaded, so it can be stopped and resumed.
2. ``build_player_match_stats`` reads those JSON files directly (no browser),
   counts events per player per match, and saves one CSV per season to
   data/raw/<season>/whoscored_player_match_stats.csv.

Event -> FPL stat mapping was checked against FPL's full 2025-26 defensive stats
(10,716 outfield player-matches). Exact per player-match: tackles 99.1%,
recoveries 98.9%, clearances+blocks+interceptions 98.0%.
- Tackles: every Tackle event (failed tackles are separate "Challenge" events).
- Clearances: excluding those with the BlockedCross qualifier; FPL leaves them out.
- Blocks: blocked shots only (Save + OutfielderBlock); BlockedPass is not counted.
- Goalkeeper recoveries differ (FPL also counts keeper pickups/claims), but
  goalkeepers get no defensive contribution points anyway.

Other stats checked against FPL 2016-17 to 2018-19 (31,150 player-matches, exact):
goals 100%, fouls 99.2%, shots off target 99.5% (FPL target_missed), big chances
created 99.0% / missed 98.7%, key passes 98.4%, dribbles 93.5%. FPL's
open_play_crosses are completed crosses only (96.9% vs open_play_crosses_completed).
FPL assists are ~25% higher (FPL's own assist rules).

Checked against WhoScored's own per-player totals in the match files (2016-17 and
2025-26, exact): touches, key passes, fouls committed, dribbles won 100%; passes
and passes completed 100% (throw-ins, keeper throws and crosses left out, as
WhoScored does); shots on target / blocked 99.3%. WhoScored's own cornersTotal
counts corners won, not taken, so corners_taken is checked per team instead
(98% of matches equal corners awarded).

Columns with no outside reference, checked for consistency instead: penalties
taken equal penalties conceded by the opponent (100% of matches); the box
coordinates used for box_touches agree with WhoScored's in-box shot zones on
99.9% of shots; 14 subset rules hold on every row (e.g. big chances scored <=
goals, six-yard shots <= shots in box); captain is always a starter; man of the
match is the top-rated player in 99% of matches.

Labelling drift across seasons (per-match league averages): big_chances rises from
3.0 (2016-17) to 4.8 (2023-24) while goals stay flat, and big_chances_created
follows; through_balls halves in 2020-21 only. Compare these within a season
rather than across seasons.

Usage:
    python -m fpl_ml.data.whoscored scrape [season ...]
    python -m fpl_ml.data.whoscored build [season ...]
"""

import json
import sys
from pathlib import Path

import pandas as pd
import soccerdata as sd

from fpl_ml.config import RAW_DIR, SEASONS

WHOSCORED_LEAGUE = "ENG-Premier League"
WHOSCORED_CACHE_DIR = Path.home() / "soccerdata" / "data" / "WhoScored"
OUTPUT_FILENAME = "whoscored_player_match_stats.csv"

STAT_COLUMNS = [
    # defensive
    "tackles", "interceptions", "clearances", "blocked_crosses", "blocked_shots", "blocked_passes",
    "recoveries",
    # shooting
    "shots", "shots_on_target", "shots_blocked", "shots_off_target", "shots_in_box", "shots_in_six_yard_box", "headed_shots",
    "big_chances", "big_chances_scored", "big_chances_missed",
    "penalties_taken", "penalties_scored", "direct_free_kick_shots", "goals",
    # chance creation
    "key_passes", "assists", "big_chances_created", "through_balls",
    "open_play_crosses", "open_play_crosses_completed", "corners_taken", "free_kicks_taken",
    # involvement
    "passes", "passes_completed", "touches", "box_touches", "dribbles_won", "dribbles_attempted",
    # discipline
    "fouls_committed", "fouls_won",
]

# Every WhoScored shot carries exactly one of these zone qualifiers
SHOT_ZONES_IN_BOX = {
    "BoxCentre", "BoxLeft", "BoxRight", "SmallBoxCentre", "SmallBoxLeft", "SmallBoxRight",
    "DeepBoxLeft", "DeepBoxRight",
}
SHOT_ZONES_SIX_YARD_BOX = {"SmallBoxCentre", "SmallBoxLeft", "SmallBoxRight"}


def whoscored_season_key(season: str) -> str:
    # '2016-17' -> '1617', WhoScored key
    start_year, end_year = season.split("-")
    return start_year[-2:] + end_year[-2:]


def season_cache_dir(season: str) -> Path:
    return WHOSCORED_CACHE_DIR / "events" / f"{WHOSCORED_LEAGUE}_{whoscored_season_key(season)}"


def scrape_events(seasons: list[str] = SEASONS, headless: bool = False) -> None:
    """Download event JSON for every game of each season into the soccerdata cache.

    Uses the cached schedules (force_cache) and skips games that fail instead of
    aborting, so re-running picks up whatever is still missing.
    """

    for season in seasons:
        print(f"--- WhoScored events: {season} ---")
        reader = sd.WhoScored(
            leagues=WHOSCORED_LEAGUE, seasons=whoscored_season_key(season), headless=headless
        )
        reader.read_events(output_fmt=None, force_cache=True, on_error="skip")
        del reader  # closes the Chrome instance before starting the next season


def _final_rating(player: dict) -> float | None:
    # WhoScored stores the rating as it developed during the match, keyed by minute
    ratings = player.get("stats", {}).get("ratings")
    if not ratings:
        return None
    return ratings[max(ratings, key=int)]


def _player_rows(match: dict) -> pd.DataFrame:
    """One row per player who appeared in the match."""
    rows = []
    for side in ["home", "away"]:
        team = match[side]
        starting_captain = team["formations"][0].get("captainPlayerId") if team.get("formations") else None
        for player in team["players"]:
            started = player.get("isFirstEleven", False)
            if not started and "subbedInExpandedMinute" not in player:
                continue  # unused substitute
            rows.append({
                "whoscored_player_id": player["playerId"],
                "player": player["name"],
                "whoscored_team_id": team["teamId"],
                "team": team["name"],
                "was_home": side == "home",
                "whoscored_position": player["position"],
                "started": started,
                "captain": player["playerId"] == starting_captain,
                "man_of_the_match": player.get("isManOfTheMatch", False),
                "rating": _final_rating(player),
            })
    return pd.DataFrame(rows)


def _count_assists(events: pd.DataFrame, is_goal: pd.Series, has_qualifier) -> pd.Series:
    """Assists per player id, found by following each assisted goal back to its pass."""
    assisted_goals = events[is_goal & has_qualifier("Assisted")]
    player_by_event = events.set_index(["teamId", "eventId"])["playerId"]
    player_by_event = player_by_event[~player_by_event.index.duplicated()]
    assisting_players = assisted_goals.apply(
        lambda goal: player_by_event.get((goal["teamId"], goal.get("relatedEventId"))), axis=1
    )
    return assisting_players.dropna().astype(int).value_counts()


def parse_match(path: Path) -> pd.DataFrame | None:
    """Per-player event counts for one cached WhoScored match file."""
    match = json.loads(path.read_text())
    if not match or not match.get("events"):
        return None

    events = pd.DataFrame(match["events"]).dropna(subset=["playerId"])
    events["playerId"] = events["playerId"].astype(int)
    event_type = events["type"].map(lambda value: value["displayName"])
    successful = events["outcomeType"].map(lambda value: value["displayName"]) == "Successful"
    qualifiers = events["qualifiers"].map(
        lambda qualifier_list: {qualifier["type"]["displayName"] for qualifier in qualifier_list}
    )

    def has_qualifier(name: str) -> pd.Series:
        return qualifiers.map(lambda names: name in names)

    def flag_column(column: str) -> pd.Series | bool:
        # isShot / isGoal / isTouch are only present on some events
        return events[column].fillna(False).astype(bool) if column in events else False

    def has_any_qualifier(names: set[str]) -> pd.Series:
        return qualifiers.map(lambda event_names: not event_names.isdisjoint(names))

    is_goal = event_type.eq("Goal") & ~has_qualifier("OwnGoal")
    # own goals are flagged as shots by the defender who scored them
    is_shot = flag_column("isShot") & ~has_qualifier("OwnGoal")
    is_pass = event_type.eq("Pass")
    is_blocked_shot = has_qualifier("Blocked")
    is_big_chance = is_shot & has_qualifier("BigChance")
    is_penalty = is_shot & has_qualifier("Penalty")
    is_set_piece_pass = has_qualifier("CornerTaken") | has_qualifier("FreekickTaken")
    is_open_play_cross = is_pass & has_qualifier("Cross") & ~is_set_piece_pass
    is_counted_pass = is_pass & ~has_any_qualifier({"ThrowIn", "KeeperThrow", "Cross"})

    counts = pd.DataFrame({
        "whoscored_player_id": events["playerId"],
        "tackles": event_type.eq("Tackle"),  # every Tackle event is a tackle won, failed ones are "Challenge"
        "interceptions": event_type.eq("Interception"),
        # FPL does not count clearances that block a cross in its CBI
        "clearances": event_type.eq("Clearance") & ~has_qualifier("BlockedCross"),
        "blocked_crosses": event_type.eq("Clearance") & has_qualifier("BlockedCross"),
        "blocked_shots": event_type.eq("Save") & has_qualifier("OutfielderBlock"),
        "blocked_passes": event_type.eq("BlockedPass"),
        "recoveries": event_type.eq("BallRecovery"),
        # shooting
        "shots": is_shot,
        # blocked shots are SavedShot events too; shots cleared off the line count as on target
        "shots_on_target": is_goal | (event_type.eq("SavedShot") & (~is_blocked_shot | has_qualifier("SavedOffline"))),
        "shots_blocked": event_type.eq("SavedShot") & is_blocked_shot & ~has_qualifier("SavedOffline"),
        "shots_off_target": event_type.isin(["MissedShots", "ShotOnPost"]),
        "shots_in_box": is_shot & has_any_qualifier(SHOT_ZONES_IN_BOX),
        "shots_in_six_yard_box": is_shot & has_any_qualifier(SHOT_ZONES_SIX_YARD_BOX),
        "headed_shots": is_shot & has_qualifier("Head"),
        "big_chances": is_big_chance,
        "big_chances_scored": is_big_chance & is_goal,
        "big_chances_missed": is_big_chance & ~is_goal,
        "penalties_taken": is_penalty,
        "penalties_scored": is_penalty & is_goal,
        "direct_free_kick_shots": is_shot & has_qualifier("DirectFreekick"),
        "goals": is_goal,
        # chance creation
        "key_passes": has_qualifier("KeyPass"),
        "big_chances_created": has_qualifier("BigChanceCreated"),
        "through_balls": is_pass & has_qualifier("Throughball"),
        # corners are usually tagged Cross too, so set pieces are left out here
        "open_play_crosses": is_open_play_cross,
        "open_play_crosses_completed": is_open_play_cross & successful,
        "corners_taken": is_pass & has_qualifier("CornerTaken"),
        # IndirectFreekickTaken passes also carry FreekickTaken
        "free_kicks_taken": (is_pass & has_qualifier("FreekickTaken")) | (is_shot & has_qualifier("DirectFreekick")),
        # involvement
        # WhoScored's own pass totals leave out throw-ins, keeper throws and crosses
        "passes": is_counted_pass,
        "passes_completed": is_counted_pass & successful,
        "touches": flag_column("isTouch"),
        # penalty box on WhoScored's 0-100 pitch approximate
        "box_touches": flag_column("isTouch") & (events["x"] >= 83) & events["y"].between(21.1, 78.9),
        "dribbles_won": event_type.eq("TakeOn") & successful,
        # an OverRun take-on (player overran the ball) is not a dribble attempt
        "dribbles_attempted": event_type.eq("TakeOn") & ~has_qualifier("OverRun"),
        # discipline: each foul is a pair of events; Unsuccessful = committed, Successful = fouled
        "fouls_committed": event_type.eq("Foul") & ~successful,
        "fouls_won": event_type.eq("Foul") & successful,
    }).groupby("whoscored_player_id").sum()
    assists = _count_assists(events, is_goal, has_qualifier)
    counts["assists"] = assists.reindex(counts.index, fill_value=0)

    players = _player_rows(match).merge(
        counts, left_on="whoscored_player_id", right_index=True, how="left"
    )
    players[STAT_COLUMNS] = players[STAT_COLUMNS].fillna(0).astype(int)
    players["cbit"] = players[["clearances", "blocked_shots", "interceptions", "tackles"]].sum(axis=1)
    players["cbirt"] = players["cbit"] + players["recoveries"]

    players.insert(0, "whoscored_game_id", int(path.stem))
    players.insert(1, "kickoff_time", match["startTime"])
    players.insert(2, "home_team", match["home"]["name"])
    players.insert(3, "away_team", match["away"]["name"])
    return players


def build_season(season: str) -> pd.DataFrame | None:
    """Aggregate every cached match of one season and save it next to the FPL raw files."""
    match_files = sorted(season_cache_dir(season).glob("*.json"))
    matches = [stats for path in match_files if (stats := parse_match(path)) is not None]
    print(f"{season}: {len(matches)} matches with events ({len(match_files)} files cached)")
    if not matches:
        return None

    season_stats = pd.concat(matches, ignore_index=True).assign(season=season)
    output_path = RAW_DIR / season / OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    season_stats.to_csv(output_path, index=False)
    print(f"Saved {len(season_stats)} player-match rows to {output_path}")
    return season_stats


def build_player_match_stats(seasons: list[str] = SEASONS) -> None:
    """Build and save each season separately."""
    built_seasons = [stats for season in seasons if (stats := build_season(season)) is not None]
    if not built_seasons:
        raise FileNotFoundError(f"No cached WhoScored events found under {WHOSCORED_CACHE_DIR / 'events'}")


def main(arguments: list[str]) -> None:
    command = arguments[0] if arguments else "build"
    seasons = arguments[1:] or SEASONS
    if command == "scrape":
        scrape_events(seasons)
    elif command == "build":
        build_player_match_stats(seasons)
    else:
        raise SystemExit(f"Unknown command {command!r}; use 'scrape' or 'build'")


if __name__ == "__main__":
    main(sys.argv[1:])
