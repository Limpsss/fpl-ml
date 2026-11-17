# Data Pipeline

How the data gets from the `fpl-data` releases to `features_master.csv`: where
each column comes from, how the sources are merged, and how player history is
turned into features without leaking the target gameweek. The features
themselves are listed in `FEATURES.md`.

## Pipeline at a glance

```text
fpl-data repo (scraping, ID mapping, validation)
        ↓  GitHub release, e.g. 2025-26-gw38
download.py: fetch the release named in config.DATA_RELEASE, check checksums
        ↓
data/raw/<release>/*.parquet: one table per source + game and player ID maps
        ↓
merge.py: FPL rows + WhoScored + Understat via the ID maps, columns from column_map.py
        ↓
data/processed/player_data.parquet: one row per FPL player-fixture
        ↓
features/: clean, aggregate to player-gameweek, build lagged features,
           join them back to fixture rows
        ↓
data/features/features_master.csv: one row per player-fixture with pre-GW features
```

`scripts/generate_data.py` runs the three steps in order. Every table stays at
**player-fixture grain**. The player-gameweek table built in
`features/history.py` is only an intermediate step for computing history.

## Data releases

Scraping, cleaning each source and linking ids across sources happen in the
separate `fpl-data` repo. It publishes each build as a GitHub release named
after the last gameweek it contains (`<season>-gw<NN>`). A release holds:

| File | Rows |
| --- | --- |
| `fpl_player_match.parquet` | One per FPL player-fixture, including 0-minute rows |
| `whoscored_player_match.parquet` | One per player who appeared in a match |
| `understat_player_match.parquet` | One per player who appeared in a match |
| `understat_team_match.parquet` | One per team per match |
| `game_id_map.parquet` | One per game, with each source's game id |
| `player_id_map.parquet` | One per WhoScored player, with the paired FPL and Understat ids |
| `manifest.json` | Release name, schema version, seasons, row counts, checksums |

`config.DATA_RELEASE` pins the release this repo uses, so a training run can
always be rebuilt from the same data; moving to newer data means changing that
line. `download.py` fetches the release with `gh release download` (the repo is
private, so `gh auth login` is needed once), then checks the schema version and
every file's checksum against the manifest. A release that is already
downloaded is checked again but not fetched again.

## Which source each column comes from

`merge.py` keeps only the columns listed in `src/fpl_ml/data/column_map.py`.
FPL columns keep their names; the others get a `whoscored_`, `understat_` or
`understat_team_` prefix.

| Source | Takes | Seasons |
| --- | --- | --- |
| FPL | Everything that scores points: minutes, goals, assists, clean sheets, goals conceded, saves, cards, own goals, penalties saved/missed, bonus, BPS, `defensive_contribution`; plus price, ownership and transfers | All |
| WhoScored | Shots and their breakdown, defending (tackles, interceptions, clearances, blocks, recoveries, CBIT/CBIRT), chance creation, set-piece duties, touches and passing, started, on-pitch position, rating | All; 4 games missing |
| Understat | Player xG, xA, xG chain, xG buildup and xG by situation; team xG/xGA, xPts, deep completions, PPDA | 2017-18 on |

The rules behind it:

- **Points come from FPL.** FPL counts some events differently, for example
  24–37% more assists than Opta, but FPL points are the target.
- **One source per stat across all seasons.** FPL's Opta xG and `starts`
  (both from 2022-23) are kept only to check the other sources against. The
  model uses Understat xG and WhoScored `started`, which cover the full
  history.
- **Shots come from WhoScored.** It agrees with Understat on 99%+ of
  player-matches, covers every season, and splits shots further (on target,
  blocked, in box, six-yard box, headed, big chances).
- **Rescale Understat xG within each season.** Its level rises against goals
  season by season: non-penalty goals/npxG falls from 0.98 (2017-18) to 0.83
  (2025-26), while Opta's xG stays close to goals. In 2025-26 Understat totals
  1,184 xG against Opta's 1,068 and 1,005 goals. `column_map.SCALE_PER_SEASON`
  lists the affected columns.
- **Compare WhoScored big chances, through balls and the defcon counts within a
  season.** Per match, big chances rise from 3.0 to 4.8, interceptions fall from
  27 to 17, clearances dip from 53 to 35 and recover, and recoveries drop from
  about 107 to 80 in 2024-25 and 2025-26. `column_map.LABEL_DRIFT` lists them.

`defensive_contribution` is FPL's own figure from 2025-26. For earlier seasons
it is to be computed from WhoScored `cbit` (defenders) or `cbirt` (midfielders
and forwards), which reproduce FPL's 2025-26 defcon points on 99.76% of rows.
Because those counts change level across seasons, a backfilled value is not on
the same scale as 2025-26's.

## Merging the sources

FPL is the base table: every FPL player-fixture row is kept, including rows
with 0 minutes, so the targets and row count are exactly FPL's. The other
sources are joined through the ID maps, never by name:

```text
FPL row --(season, fixture)--> game_id_map ----> whoscored_game_id, understat_match_id
        --(stable_player_id)--> player_id_map --> whoscored_player_id, understat_player_id
```

Then WhoScored and Understat player stats are joined on (game id, player id),
and Understat team stats on (understat game id, `was_home`), giving the
player's own team's numbers in that game. The game map also supplies `team`
and `opponent` names (in WhoScored's spelling) for every season, since FPL's
own `team` column only exists from 2020-21. The merge stops with an error if a
join changes the row count.

Missing values follow one rule: **0 means "didn't happen", NaN means "not
measured"**.

- WhoScored and Understat only list players who came on. A player with 0 FPL
  minutes in a game the source covers did nothing in it, so their counts are
  0 and `whoscored_started`, `whoscored_captain` and `whoscored_man_of_the_match`
  are False. Rating and position stay NaN.
- A game the source doesn't have stays NaN: all of 2016-17 for Understat, and
  the 4 games WhoScored never had (Burnley v Sheff Utd 2019-20; Tottenham v
  Chelsea, Southampton v Burnley and Crystal Palace v Norwich 2021-22).
- A player who played but has no row in the source also stays NaN. In the
  2025-26-gw38 release that is 6 short appearances.

On that release the merge matches 99.2–100% of FPL appearances to WhoScored in
every season, and 99.98–100% to Understat from 2017-18.

## Player identity across seasons

`stable_player_id` (FPL's `code`) stays the same across seasons and is what history is grouped by.

`position_id` is FPL's position (1 GK, 2 DEF, 3 MID, 4 FWD), which decides scoring.
`whoscored_position` is where the player actually lined up.

Rolling history is grouped by `stable_player_id`, so a returning player's
history carries across season boundaries. For example, GW1 of a new season can
use that player's previous-season fixtures. This is valid historical
information, though it may be less representative after a long break, transfer,
or role change.

## Fixture outcomes

`add_targets()` in `features/targets.py` adds what happened to the player in
each fixture.

| Column | Meaning |
| --- | --- |
| `appearance` | Played any minutes (1 FPL point) |
| `played_60_min` | Played 60+ minutes (2 FPL points) |
| `appearance_class` | 0 minutes, 1–59 or 60+: the appearance model's target |
| `whoscored_started` | In the starting line-up (filled, see below) |

Starts come from WhoScored's line-up, which covers every season. FPL's own
`starts` only exists from 2022-23 GW16, and where both exist they agree on 100%
of rows. `add_targets()` fills `whoscored_started` in place where WhoScored has
no row (249 rows, mostly its 4 missing games): a player with 46+ minutes counts
as having started. So from this step on the column isn't purely WhoScored's;
`player_data.parquet` still holds NaN there.

## Fixture and player-gameweek rows

There is one row per player per fixture, including rows where the player
recorded zero minutes, so counting rows within a player-gameweek gives the
number of fixtures that player had in that GW.

`build_player_gameweeks()` in `features/history.py` groups by:

```text
stable_player_id, season_start, gameweek
```

and builds one row per player-GW. Every fixture column becomes
`gameweek_<column>` by one of two rules, set by two lists in `history.py`:

| List | Rule | Columns |
| --- | --- | --- |
| `FIRST` | The value going into the GW | Price, ownership and transfers (`column_map.FPL_MARKET`) |
| `SUMS` | Summed with `min_count=1` | FPL scoring stats, the fixture outcomes from `add_targets()`, every WhoScored and Understat stat in `column_map.py`, and the per-source minutes |

`gameweek_fixture_count` keeps the number of fixtures, so a double GW is one
history row that still counts as two fixtures. The `gameweek_` prefix keeps
these apart from fixture-level columns of the same name: a double GW can have
180 `gameweek_minutes`. A stat added to `column_map.py` is aggregated without
any change here.

Every sum uses `min_count=1`, so a GW where every value is NaN stays NaN
instead of becoming 0. That keeps the merge's rule: NaN means "not measured"
(a game the source didn't cover, or `defensive_contribution` before 2025-26),
while a real 0 means nothing happened. FPL columns have no NaN, so for them it
changes nothing.

`whoscored_minutes` and `understat_minutes` hold the minutes played in games
that source covered, built from `whoscored_game_id` and `understat_match_id`.
They are the denominators for that source's per-90 rates, so a game the source
lacks, including one half of a double GW, doesn't dilute them.

`PLAYER_GW_COLUMNS` lists every column the table gets besides the group keys.
Print it with `python -m fpl_ml.data.features.history`. Feature modules name
columns through `gw()`: `gw("total_points")` gives `"gameweek_total_points"`,
and a column that isn't aggregated raises an error saying which list to add it
to. A test checks the built table's columns equal
`GROUP_COLUMNS + PLAYER_GW_COLUMNS`.

The fixture rows themselves are kept for modelling; features are computed on
the player-GW table and joined back.

## Lagged history features

Each feature group in `features/` (`playing_time`, `discipline`, `market`,
`attacking`, `points`) takes the player-GW table and returns only its new
columns. `build_features()` joins them back to every fixture row of the
player-GW, so both fixtures of a double GW get identical pre-GW values. It
refuses feature names that clash with each other or with fixture columns.

The groups share a few helpers in `history.py`:

| Helper | What it gives for player-GW *t* |
| --- | --- |
| `lag()` | The value from the player's previous player-GW (crosses seasons) |
| `lag_within_season()` | The previous player-GW in the same season; NaN in the season's first |
| `lagged_rolling_sum()` | Sum over the previous *n* player-GWs, excluding *t* |
| `lagged_season_sum()` | Season-to-date total before *t* |
| `per_fixture()` | A total divided by its fixture count |

Rates sum both the outcome and the exposure over the window before dividing,
so a past double GW contributes two fixtures (and its total minutes) rather
than making a two-match total look like a single-match rate.

The xG/xA per-90 rates use Understat and divide by `gameweek_understat_minutes`:
the rolling sums skip NaN, and the denominator only counts minutes in games
Understat covered, so a window that reaches back into 2016-17 is not diluted.
When no gameweek in the window has Understat data (all of 2016-17), the
feature is NaN rather than 0. Understat xG is not rescaled per season yet.

Market features are the exception to the shift: price, ownership and transfers
in row *t* are the values going into GW *t*, all known at its deadline. Only
`price_change` looks back, to the previous GW of the same season.

## Blanks, partial history, and cold starts

- A blank GW has no fixture rows, so no player-gameweek history row is created
  for it. Rolling windows skip blank GWs. Consequently, "previous 3" means the
  previous 3 player-GWs with fixture data, not necessarily 3 consecutive
  calendar GWs.
- `min_periods=1` allows a rolling rate to use whatever prior history exists;
  early windows do not wait until they contain 3 or 5 records.
- When a player has no prior fixture history, most rolling features are filled
  with zero, and `rolling_fixture_count_n = 0` marks that there was no history.
  The xG/xA rates, last-GW, 10-GW and season-to-date rates stay NaN instead.
  Each feature's missing value is listed in `FEATURES.md`.
- For a returning player, prior-season history is used. For a player with no
  history in the dataset, there is not yet a position/team prior or other
  fallback implemented.
- 2016-17 has no Understat data. It is still useful as history, so 2017-18 GW1
  isn't a cold start for every player, but its Understat-based features are NaN.
- A player with no fixture in a target GW has no fixture prediction row; their
  gameweek total should be zero when fixture predictions are aggregated for
  transfer decisions.

## Leakage and evaluation notes

- History features are shifted before being joined to fixture rows, preventing
  outcomes from the target GW—including the first fixture of a double GW—from
  entering features for another fixture in that same GW.
- Same-game columns from WhoScored and Understat (shots, xG, rating, started …)
  describe the fixture being predicted. They are inputs for history features
  only and must never be model features as they are.
- `was_home` is known before the fixture. The current baseline feature list
  uses it alongside lagged historical rates, not same-fixture result columns.
- Rescaling Understat xG by a season's own goal total would use results from
  later in that season. In backtests, use the previous season's factor or a
  running one.
- A season-based holdout can still use actual earlier GWs from the held-out
  season for later predictions if the evaluation simulates updating features
  before each GW deadline. It should not be interpreted as predicting the
  entire season at once without observing intervening results.
- The baseline currently reports fixture-row MSE. Since transfer decisions
  use player-GW totals, also aggregate fixture predictions and actual points by
  player, season, and gameweek when evaluating gameweek-level performance.
