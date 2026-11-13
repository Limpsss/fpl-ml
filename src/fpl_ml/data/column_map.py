"""Which columns the master dataset takes from each source.

The merge (FPL -> data/reference/*_id_map.csv -> WhoScored and Understat) keeps only
the columns listed here. FPL columns keep their names; WhoScored and Understat columns
get a `whoscored_` or `understat_` prefix, so each name says where its numbers came from.

Rules behind the choices:
1. Anything that decides FPL points comes from FPL, even where another source counts it
   slightly differently (FPL counts 24-37% more assists than Opta), because the target is FPL points.
2. Every other stat comes from the one source that covers all seasons with one
   definition. A feature that switches source between seasons gets a step change
   that a model will learn as if it were real.
3. Where two sources agree (shots: WhoScored and Understat match on 99%+ of
   player-matches), take the one with more detail and wider season coverage.

Season coverage (missing seasons stay NaN, never 0):
- FPL: all seasons, except 2019-20 GW39-47 (post-COVID restart), which ingest.py does not fetch yet.
- WhoScored: all seasons; 4 matches have no WhoScored data.
- Understat: 2017-18 onward. 2016-17 has no export.
- FPL columns that start later (expected_*, starts, defensive_contribution) are absent
  from earlier seasons' files; the merge should add them as NaN.
- FPL 2016-17 to 2018-19 have `id_x`/`id_y` instead of `id`, a leftover from the
  merge in ingest.py.
"""

# ---------------------------------------------------------------- FPL (names unchanged)

FPL_KEYS = [
    "season", "gameweek", "fixture", "kickoff_time", "id", "stable_player_id",
    "first_name", "second_name", "web_name", "position_id", "opponent_team", "was_home",
    "team_h_score", "team_a_score",
]
FPL_SCORING = [
    "total_points", "minutes", "goals_scored", "assists", "clean_sheets", "goals_conceded",
    "own_goals", "penalties_saved", "penalties_missed", "yellow_cards", "red_cards", "saves",
    "bonus", "bps",
    "defensive_contribution",  # 2025-26 on; earlier seasons are computed from whoscored_cbit/cbirt
]
FPL_MARKET = ["value", "selected", "transfers_in", "transfers_out", "transfers_balance"]

# kept to check the other sources against. Opta xG exists only from
# 2022-23 GW16, and `starts` only from 2022-23 (use whoscored_started instead)
FPL_CHECK_ONLY = [
    "expected_goals", "expected_assists", "expected_goal_involvements",
    "expected_goals_conceded", "starts",
]

FPL_COLUMNS = FPL_KEYS + FPL_SCORING + FPL_MARKET + FPL_CHECK_ONLY

# Left out on purpose:
# - influence, creativity, threat, ict_index: an index of the same events WhoScored counts directly
# - xP: unclear whether it is FPL's estimate from before the deadline; check for leakage before using
# - tackles, recoveries, clearances_blocks_interceptions: only 2016-19 and 2025-26, and
#   2016-19 tackles use another definition (38-62% of WhoScored's); WhoScored has all seasons
# - key_passes, big_chances_*, attempted_passes, dribbles, etc.: 2016-19 only
# - name, position, team: position_id and the id maps cover them; position and team are 2020-21 on only

# ---------------------------------------------------------------- WhoScored (prefix whoscored_)

WHOSCORED_KEYS = ["whoscored_game_id", "whoscored_player_id"]  # already prefixed

WHOSCORED_ROLE = ["started", "whoscored_position", "captain", "man_of_the_match", "rating"]

WHOSCORED_DEFENDING = [
    "tackles", "interceptions", "clearances", "blocked_crosses", "blocked_shots",
    "blocked_passes", "recoveries", "cbit", "cbirt",
]

WHOSCORED_SHOOTING = [
    "shots", "shots_on_target", "shots_blocked", "shots_off_target", "shots_in_box",
    "shots_in_six_yard_box", "headed_shots", "big_chances", "big_chances_scored",
    "big_chances_missed", "penalties_taken", "penalties_scored", "direct_free_kick_shots",
]

WHOSCORED_CREATING = [
    "key_passes", "big_chances_created", "through_balls", "open_play_crosses",
    "open_play_crosses_completed",
]

# who takes corners, free kicks and penalties (penalties_taken is under shooting)
WHOSCORED_SET_PIECES = ["corners_taken", "free_kicks_taken"]

WHOSCORED_INVOLVEMENT = [
    "passes", "passes_completed", "touches", "box_touches", "dribbles_won",
    "dribbles_attempted", "fouls_committed", "fouls_won",
]

WHOSCORED_COLUMNS = (WHOSCORED_KEYS + WHOSCORED_ROLE + WHOSCORED_DEFENDING + WHOSCORED_SHOOTING
                     + WHOSCORED_CREATING + WHOSCORED_SET_PIECES + WHOSCORED_INVOLVEMENT)

# Left out: goals and assists (from FPL); player, team and team names, kickoff_time (from the id maps)

# ---------------------------------------------------------------- Understat (prefix understat_)

UNDERSTAT_PLAYER_KEYS = ["understat_match_id", "understat_player_id"]  # already prefixed

UNDERSTAT_PLAYER = [
    "xg", "xa", "xg_chain", "xg_buildup",
    "npxg", "open_play_xg", "set_piece_xg", "penalty_xg", "headed_xg",
]

UNDERSTAT_PLAYER_COLUMNS = UNDERSTAT_PLAYER_KEYS + UNDERSTAT_PLAYER

# Left out: minutes (differ from FPL around substitutions), goals, own_goals, assists,
# cards (from FPL), shots and key_passes (from WhoScored), understat_position (WhoScored's is used)

# one row per team-match, joined on (understat_match_id, was_home); the *_against /
# *_allowed columns are the opponent's attacking numbers
UNDERSTAT_TEAM = [
    "xg", "xga", "npxg", "npxga", "xpts", "deep", "deep_allowed", "ppda", "ppda_allowed",
]
# Team xG is summed from shots. Understat's own team xG (team-match-logs.csv) counts a
# chain of rebound shots as one chance and may describe team strength better; the
# loader does not output it yet.

# ---------------------------------------------------------------- treatment notes

# Understat's xG rises against goals season by season: non-penalty goals/npxG falls from
# 0.98 (2017-18) to 0.93 (2018-22), 0.90 (2022-24), 0.86 (2024-25) and 0.83 (2025-26), and
# npxG per shot from 0.103 to 0.119. Opta's xG stays close to goals over the same seasons,
# so Understat/Opta goes from 1.03 (2022-23) to 1.11. Every penalty is 0.7612. Player
# rankings agree with Opta every season (season-total corr 0.993). Rescale within each
# season before pooling seasons.
SCALE_PER_SEASON = [f"understat_{column}" for column in UNDERSTAT_PLAYER if column != "penalty_xg"]

# WhoScored labelled these differently over the years: big chances per match rise from
# 3.0 (2016-17) to 4.8 (2023-24) while goals stay flat, and through balls halve in
# 2020-21 only. Compare them within a season, not across seasons.
#
# The defensive counts that make up CBIT/CBIRT also change level (per match, both teams):
# interceptions fall from 26.8 (2016-17) to 16.6 (2025-26), clearances go from 53 to 35
# (2020-21) and back to 53, and recoveries drop from ~107 to 83 (2024-25) and 80 (2025-26).
# Defcon backfilled for seasons before 2025-26 from these counts is not on 2025-26's scale.
LABEL_DRIFT = [f"whoscored_{column}" for column in
               ["big_chances", "big_chances_scored", "big_chances_missed", "big_chances_created", "through_balls",
                "interceptions", "clearances", "recoveries", "cbit", "cbirt"]]


def prefixed(columns: list[str], prefix: str) -> dict[str, str]:
    """Rename map for a source's columns; ids that already carry the prefix stay as they are."""
    return {column: column if column.startswith(prefix) else prefix + column for column in columns}
