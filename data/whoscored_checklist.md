# WhoScored integration checklist (2026-11-10)

## Done

- [x] Tested parsing FotMob's HTML table with BeautifulSoup (works), then chose WhoScored through soccerdata instead
- [x] Wrote `src/fpl_ml/data/whoscored.py` with a `scrape` command (fills soccerdata's cache, can stop and resume) and a `build` command (no browser, writes `data/raw/<season>/whoscored_player_match_stats.csv`)
- [x] Scraped and built 2016-17 to 2025-26: 3,796 matches
- [x] Found 4 matches WhoScored itself has no data for. These stay NaN, never 0
- [x] Made the code readable: full names, and the `whoscored_` prefix on IDs
- [x] **Defcon:** matched FPL's 2025-26 numbers. Tackles 99.1%, CBI 98.0% after leaving out blocked crosses, recoveries 98.9%. Defcon points agree on 99.76% of player-matches
- [x] Confirmed FPL's formula: GK 0, DEF = `cbit`, MID/FWD = `cbirt`
- [x] Added attacking, chance-creation, involvement and discipline stats, plus rating, captain and man of the match
- [x] **Checked those stats** against FPL 2016-19, WhoScored's own per-player totals, consistency rules, and FotMob spot checks
- [x] **Fixed counting bugs:**
  - [x] assists (now followed back from each goal to the pass)
  - [x] shots on target (blocked shots were counted as on target)
  - [x] own goals counted as shots
  - [x] passes (throw-ins, keeper throws and crosses now left out)
  - [x] dribble attempts (overrun ball no longer counts)
- [x] Recorded the changes in WhoScored's tagging over seasons (big chances, and through balls in 2020-21) in the docstring
- [x] **FPL data fixes in `src/fpl_ml/data/ingest.py`:** UTF-8 reading with Latin-1 fallback (garbled names), and removal of duplicate rows (Kroupi, Gannon-Doak)
- [x] Added `WHOSCORED_TO_FPL_TEAM` to `config.py`
- [x] **Test merge of WhoScored into FPL for 2025-26:** 100% of player-matches with minutes matched. Uses kickoff time converted to UTC + team + name, with a surname fallback

## Understat and ID maps (2026-11-13)

- [x] Understat 2017-18 export from xgtables.io in `data/raw/2017-18/xgtablesio/`
- [x] **Checked the WhoScored shot columns against Understat** (per player-match, exact):
  - goals 100%, penalties 100%, direct free kicks 99.97%
  - headed shots 99.6%, off target 99.6%, in box 99.3%
  - shots 99.2%, on target 99.1%, key passes 98.9%, blocked 98.8%
- [x] `src/fpl_ml/data/understat.py` writes `understat_player_match_stats.csv` (xG, xA, npxG, xG split by situation and body part) and `understat_team_match_stats.csv` (xG/xGA summed from shots, deep, PPDA, xPts)
- [x] `src/fpl_ml/data/id_mapping.py` writes `data/reference/game_id_map.csv` and `player_id_map.csv`:
  - players are paired by shared appearances plus stat agreement, not by name; names only break ties
  - nicknames such as Trezeguet, Beto and Chicharito pair correctly
  - manual fixes go in `player_id_overrides.csv`
  - FPL rows with minutes join to WhoScored at 99.2–100% in every season
- [x] Added `UNDERSTAT_TO_WHOSCORED_TEAM` to `config.py`
- [x] Understat 2025-26 export built and checked against WhoScored and FPL: shots, goals, assists and cards match on 99-100% of player-matches; xG runs ~11% above Opta
- [x] Understat 2018-19 to 2024-25 added; all 9 seasons checked against WhoScored and FPL (2026-11-13): 99-100% agreement on goals, shots, penalties, assists and cards every season; ID maps rebuilt (1,756 players paired to Understat)
- [x] **Column map** in `src/fpl_ml/data/column_map.py`: which columns the master dataset takes from FPL, WhoScored and Understat (summary in DATA_PIPELINE.md)

## Still to do

- [ ] Rebuild FPL 2025-26 (`fetch_and_merge_season('2025-26')`), then re-run preprocess and features
- [ ] **FPL 2019-20 is missing the post-COVID restart:** vaastav numbers those gameweeks 39–47, but `ingest.py` only fetches gw1–38, so 91 fixtures are missing (FPL has 289 of 380). Burnley v Sheff Utd (5 Jul 2020) is also missing from WhoScored, so it needs FPL's kickoff time, and Jack Rodwell (his only Understat game) stays unpaired until then
- [ ] Build the merge into the pipeline: FPL → `game_id_map`/`player_id_map` → WhoScored and Understat, with `whoscored_`/`understat_` prefixes
- [ ] Compute `defensive_contribution` from FPL position after the merge. WhoScored interceptions, clearances and recoveries change level across seasons, so backfilled defcon isn't on 2025-26's scale
- [ ] FPL `tackles` in 2016-19 are only 38–62% of WhoScored's, so FPL used a different definition. Don't mix them with 2025-26 tackles
- [ ] Choose how to rescale Understat xG per season. Non-penalty goals/npxG falls from 0.98 (2017-18) to 0.83 (2025-26) while Opta stays near 1. Scaling by a season's own goals uses that whole season's results, so use a trailing factor in backtests
- [ ] Switch the rolling xG/xA features from FPL `expected_goals`/`expected_assists` to Understat after the merge
- [ ] Team-level WhoScored file (shots and big chances conceded, errors) for the clean sheet and goals conceded models
