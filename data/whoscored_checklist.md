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

## Still to do

- [ ] Rebuild FPL 2025-26 (`fetch_and_merge_season('2025-26')`), then re-run preprocess and features
- [ ] Build the merge into the pipeline: called per season from `preprocess.py`, matching code in its own module, `whoscored_` prefix at merge, and opponent-based matching for 2016-17 to 2019-20
- [ ] Compute `defensive_contribution` from FPL position after the merge
- [ ] Check the shot columns against Understat once it's back online
- [ ] Team-level WhoScored file (shots and big chances conceded, errors) for the clean sheet and goals conceded models
