# Data Pipeline and Feature Notes

This file records how the current ingestion and feature code represents player
identity, fixtures, gameweeks, and rolling form. It describes the implementation
in `src/fpl_ml/data/` and the baseline feature list in
`src/fpl_ml/models/feature_sets.py`.

## Pipeline at a glance

```text
FPL historical gameweek files
        ↓
ingest.py: join season-local player ID to cross-season player code
        ↓
merged_gameweeks.csv: one player-fixture row, including zero-minute rows
        ↓
preprocess.py: concatenate seasons and add season_start
        ↓
features.py: mask untracked 2022-23 stats, aggregate history to
             player-gameweek, build lagged rates, and join those rates back
             to fixture rows
        ↓
features_master.csv: one row per player-fixture with pre-gameweek features
```

The feature dataset remains at **player-fixture grain**. The player-gameweek
table built in `features.py` is an intermediate history table used to compute
rolling features; it does not replace the fixture-level rows used for training
and prediction.

## Player identity across seasons

In `ingest.py`, each season's `players_raw.csv` supplies player metadata:

- `id` is the season-local player ID. Raw gameweek rows carry this value as
  `element`.
- `code` is copied into `stable_player_id` and is used to identify the same
  player across seasons.
- `element_type` is renamed to `position_id`.

The ingestion code joins raw gameweek rows to player metadata with
`element == id`, checks that every joined row has a `stable_player_id`, and then
drops `element`. The resulting data keeps both the season-local `id` and the
cross-season `stable_player_id`.

Rolling history is grouped by `stable_player_id`, so a returning player's
history carries across season boundaries. For example, GW1 of a new season can
use that player's previous-season fixtures. This is valid historical
information, though it may be less representative after a long break, transfer,
or role change.

## Untracked stats and the starts proxy

FPL only records `expected_goals`, `expected_assists`,
`expected_goal_involvements`, `expected_goals_conceded` and `starts` from
2022-23 GW16 onwards. Earlier seasons hold NaN, but 2022-23 GW1–15 hold 0 for
every player. `mask_untracked_stats()` sets those GW1–15 values to NaN so a
placeholder zero is never read as "no xG" or "did not start".

Because real `starts` is missing for most of the history, `add_features()`
derives `starts_proxy = minutes >= 46` for every row. It matches FPL's `starts`
on 98.6% of the rows where that column exists.

## Which source each column comes from

The master dataset will combine FPL, WhoScored and Understat, joined through
`data/reference/game_id_map.csv` and `player_id_map.csv`. The exact columns
taken from each source are listed in `src/fpl_ml/data/column_map.py`. FPL
columns keep their names; the others get a `whoscored_` or `understat_` prefix.

| Source | Takes | Seasons |
| --- | --- | --- |
| FPL | Everything that scores points: minutes, goals, assists, clean sheets, goals conceded, saves, cards, own goals, penalties saved/missed, bonus, BPS, `defensive_contribution`; plus price, ownership and transfers | All (2019-20 GW39–47 not fetched yet) |
| WhoScored | Shots and their breakdown, defending (tackles, interceptions, clearances, blocks, recoveries, CBIT/CBIRT), chance creation, set-piece duties, touches and passing, started, on-pitch position, rating | All |
| Understat | Player xG, xA, xG chain, xG buildup and xG by situation; team xG/xGA, xPts, deep completions, PPDA | 2017-18 on |

The rules behind it:

- **Points come from FPL.** FPL counts some events differently, for example
  24–37% more assists than Opta, but FPL points are the target.
- **One source per stat across all seasons.** FPL's Opta xG (from 2022-23)
  and `starts` (from 2022-23) are kept only to check the other sources against.
  The model uses Understat xG and WhoScored `started`, which cover the full
  history. The current rolling xG/xA features still read FPL's
  `expected_goals`/`expected_assists` and should switch once the merge exists.
- **Shots come from WhoScored.** It agrees with Understat on 99%+ of
  player-matches, covers every season, and splits shots further (on target,
  blocked, in box, six-yard box, headed, big chances).
- **Rescale Understat xG within each season.** Its level rises against goals
  season by season: non-penalty goals/npxG falls from 0.98 (2017-18) to 0.83
  (2025-26), while Opta's xG stays close to goals. In 2025-26 Understat totals
  1,184 xG against Opta's 1,068 and 1,005 goals.
- **Compare WhoScored big chances, through balls and the defcon counts within a
  season.** Per match, big chances rise from 3.0 to 4.8, interceptions fall from
  27 to 17, clearances dip from 53 to 35 and recover, and recoveries drop from
  about 107 to 80 in 2024-25 and 2025-26.

`defensive_contribution` is FPL's own figure from 2025-26. For earlier seasons
it is to be computed from WhoScored `cbit` (defenders) or `cbirt` (midfielders
and forwards), which reproduce FPL's 2025-26 defcon points on 99.76% of rows.
Because those counts change level across seasons, a backfilled value is not on
the same scale as 2025-26's.

## Fixture and player-gameweek rows

The source data contains one row per player per fixture, including rows where
the player recorded zero minutes. Therefore, counting rows within a
player-gameweek gives the number of fixtures represented for that player in
that GW.

`aggregate_player_gameweeks()` groups by:

```text
stable_player_id, season, gameweek
```

It creates these intermediate values:

| Intermediate column | Calculation |
| --- | --- |
| `gameweek_fixture_count` | Number of player-fixture rows in the GW |
| `gameweek_xG` | Sum of fixture xG in the GW; NaN if xG was not recorded |
| `gameweek_xA` | Sum of fixture xA in the GW; NaN if xA was not recorded |
| `gameweek_xG_minutes` | Minutes in fixtures where xG was recorded; NaN if none |
| `gameweek_points` | Sum of fixture points in the GW |
| `gameweek_minutes` | Sum of fixture minutes in the GW |
| `gameweek_appearances` | Fixtures in the GW with minutes > 0 |
| `gameweek_starts` | Sum of `starts_proxy` in the GW |

Summing outcomes combines a double GW into one historical player-GW record,
while `gameweek_fixture_count` preserves the number of fixture opportunities.
The original fixture rows are retained for modeling.

## Rolling features

`add_rolling_features()` sorts the player-gameweek history by player, season,
and gameweek. Each rolling calculation groups by `stable_player_id`, shifts by
one record, and then sums over the previous 3 or 5 player-gameweek records.
The shift excludes the target GW's outcomes. The calculated history features
are joined back using `stable_player_id`, `season`, and `gameweek`, so every
fixture row for the same player in a double GW receives identical pre-GW
history.

For a window of *n* prior player-gameweeks, the current rates are:

| Feature | Calculation | Why |
| --- | --- | --- |
| `rolling_fixture_count_n` | Sum of `gameweek_fixture_count` | Records historical fixture exposure |
| `rolling_points_per_fixture_n` | Sum of prior `gameweek_points` ÷ prior fixture count | Makes point history comparable across single and double GWs |
| `rolling_minutes_per_fixture_n` | Sum of prior `gameweek_minutes` ÷ prior fixture count | Represents recent minutes per match, including zero-minute fixtures |
| `rolling_appearances_per_fixture_n` | Sum of prior `gameweek_appearances` ÷ prior fixture count | Share of recent fixtures the player featured in |
| `rolling_starts_per_fixture_n` | Sum of prior `gameweek_starts` ÷ prior fixture count | Share of recent fixtures the player started (proxy) |
| `rolling_xG_per90_n` | 90 × sum of prior `gameweek_xG` ÷ prior xG-tracked minutes | Normalizes attacking output for playing time |
| `rolling_xA_per90_n` | 90 × sum of prior `gameweek_xA` ÷ prior xG-tracked minutes | Normalizes chance creation for playing time |

Here, `n` is 3 or 5. The windows use sums of both outcomes and exposure before
dividing. Thus a past double GW contributes two fixtures (and its total
minutes) to the rate rather than making a two-match total look like a
single-match rate.

The xG/xA rates only use gameweeks where xG was recorded: the rolling sums skip
NaN, and the denominator is minutes from tracked fixtures, so a window that
spans the start of tracking is not diluted by untracked minutes. When no
gameweek in the window has xG data (every row before 2022-23 GW17), the
feature is NaN rather than 0.

The baseline model currently selects these rolling features, both window sizes,
and `was_home`; the direct target remains fixture-level `total_points`.

## Blanks, partial history, and cold starts

- A blank GW has no fixture rows, so no player-gameweek history row is created
  for it. Rolling windows skip blank GWs. Consequently, “previous 3” means the
  previous 3 player-GWs with fixture data, not necessarily 3 consecutive
  calendar GWs.
- `min_periods=1` allows a rolling rate to use whatever prior history exists;
  early windows do not wait until they contain 3 or 5 records.
- When a player has no prior fixture history, undefined rolling features are
  filled with zero, except the xG/xA rates, which stay NaN (see above). In that case, zero means “no usable history yet,” not
  necessarily “the player's true rate is zero.” The rolling fixture-count
  feature helps distinguish no history from a player with prior fixtures but
  low output.
- For a returning player, prior-season history is used. For a player with no
  history in the dataset, there is not yet a position/team prior or other
  fallback implemented.
- A player with no fixture in a target GW has no fixture prediction row; their
  gameweek total should be zero when fixture predictions are aggregated for
  transfer decisions.

## Leakage and evaluation notes

- Rolling features are shifted before being joined to fixture rows, preventing
  outcomes from the target GW—including the first fixture of a double GW—from
  entering features for another fixture in that same GW.
- `was_home` is known before the fixture. The current baseline feature list
  uses it alongside lagged historical rates, not same-fixture result columns.
- A season-based holdout can still use actual earlier GWs from the held-out
  season for later predictions if the evaluation simulates updating features
  before each GW deadline. It should not be interpreted as predicting the
  entire season at once without observing intervening results.
- The baseline currently reports fixture-row MSE. Since transfer decisions
  use player-GW totals, also aggregate fixture predictions and actual points by
  player, season, and gameweek when evaluating gameweek-level performance.
