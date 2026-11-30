# Features

Catalog of the model features built by `src/fpl_ml/data/features/`, and which
features each component model uses. How the pipeline aggregates history and
avoids leakage is described in `DATA_PIPELINE.md`.

Every feature is known before the gameweek deadline. Unless a group says
otherwise, features are computed on the player-gameweek table from the
player's *previous* player-GWs and joined back to every fixture row of the
GW, so both fixtures of a double GW get the same values.

Terms used below:

- **player-GW**: one row per player per gameweek with fixtures. Blank GWs
  have no row, so "last 3" means the last 3 player-GWs, not calendar GWs.
- **per fixture**: totals divided by the number of fixtures, so a double GW
  counts as two fixtures, not one big game.
- **Crosses seasons**: whether the history window continues from the
  previous season (grouped by player) or restarts each season.

## Feature catalog

### Raw columns

Columns from `player_data.parquet` that are used as they are, without a feature
group. All are known before kickoff.

| Feature | About | Description | Missing value |
| --- | --- | --- | --- |
| `position_id` | player | FPL position: 1 GK, 2 DEF, 3 MID, 4 FWD | — |
| `was_home` | fixture | Home fixture | — |

### Playing time — `playing_time.py`

| Feature | Description | Crosses seasons | Missing value |
| --- | --- | --- | --- |
| `minutes_last_gw` | Minutes per fixture in the previous player-GW | yes | NaN (first player-GW) |
| `started_last_gw` | Share of fixtures started in the previous player-GW (0.5 possible after a double GW) | yes | NaN (first player-GW) |
| `rolling_fixture_count_{3,5}` | Fixtures in the last 3/5 player-GWs | yes | 0 |
| `rolling_minutes_per_fixture_{3,5}` | Minutes per fixture, last 3/5 player-GWs | yes | 0 |
| `rolling_appearances_per_fixture_{3,5}` | Share of fixtures with minutes > 0, last 3/5 player-GWs | yes | 0 |
| `rolling_starts_per_fixture_{3,5}` | Share of fixtures started, last 3/5 player-GWs | yes | 0 |
| `minutes_per_fixture_10` | Minutes per fixture, last 10 player-GWs | yes | NaN (first player-GW) |
| `season_minutes_per_fixture` | Minutes per fixture so far this season | no | NaN (first player-GW of the season) |


The rolling features are 0-filled when there is no history; a
`rolling_fixture_count_n` of 0 marks those rows. Keeping NaN instead made no
difference for HGB and was worse for the random forest in the minutes-model
experiments.

### Discipline — `discipline.py`

| Feature | Description | Crosses seasons | Missing value |
| --- | --- | --- | --- |
| `red_last_gw` | Red card in the previous player-GW | yes | 0 |
| `reds_last_3` | Red cards in the last 3 player-GWs | yes | 0 |
| `season_yellows` | Yellow cards this season before this GW | no | 0 |
| `yellow_ban` | 1 if the player probably serves a yellow-card ban this GW: just reached 5 yellows by GW19, 10 by GW32, or 15 | no | 0 |

`yellow_ban` counts FPL gameweeks, not the club's league matches, so it
misses some bans after postponements and flags the whole GW in a double GW.

### Market — `market.py`

Each row holds the values going *into* this GW, which are known
at its deadline.

| Feature | Description | Missing value |
| --- | --- | --- |
| `price` | FPL price this GW (55 = £5.5m) | — |
| `price_change` | Price change since the previous player-GW of the same season | NaN (first player-GW of the season) |
| `log_selected` | log(1 + managers owning the player) at the deadline | — |
| `net_transfers_pct` | Net transfers into this GW ÷ owners before them | — |
| `transfers_in_pct` | Transfers in ÷ owners before them | — |
| `transfers_out_pct` | Transfers out ÷ owners before them | — |

"Owners before them" is `selected − transfers_balance`, plus 1000 so
low-owned players don't get huge ratios.

### Attacking — `attacking.py`

Rates are per 90 over the minutes of games the stat's source covered
(`gameweek_understat_minutes` or `gameweek_whoscored_minutes`), so a window
that reaches games a source has no data for is not diluted. Understat covers
2017-18 on, so its rates are NaN for all of 2016-17; WhoScored covers every
season. Every rate is NaN when no game in the window was covered, and 0 when
covered but the player had no minutes.

| Feature | Description | Crosses seasons | Missing value |
| --- | --- | --- | --- |
| `rolling_xG_per90_{3,5}` | Understat xG per 90, last 3/5 player-GWs | yes | NaN (no covered GW); 0 if covered but no minutes |
| `rolling_xA_per90_{3,5}` | Understat xA per 90, last 3/5 player-GWs | yes | NaN (no covered GW); 0 if covered but no minutes |
| `rolling_{npxg,headed_xg,set_piece_xg,xg_chain}_per90_38` | Understat stats per 90, last 38 player-GWs | yes | NaN (no covered GW); 0 if covered but no minutes |
| `rolling_{shots,shots_in_box,box_touches,shots_in_six_yard_box,touches}_per90_38` | WhoScored stats per 90, last 38 player-GWs | yes | NaN (no covered GW); 0 if covered but no minutes |
| `rolling_npxg_per90_10`, `rolling_box_touches_per90_10` | The same, last 10 player-GWs (ablation: does a short window add anything to the long one?) | yes | as above |
| `rolling_understat_minutes_{38,10}` | Minutes in Understat-covered games, last 38/10 player-GWs: how much evidence the rates rest on | yes | NaN (no covered GW) |
| `rolling_penalties_taken_38` | Penalties taken, last 38 player-GWs. A count, not a rate: taking penalties is a role, and per 90 it's noisy | yes | NaN (no covered GW) |

The 38-GW window and the stats come from `goals_experiments.ipynb`: longer
windows improved the shrunk-xG baseline up to about 38 player-GWs and then
stayed flat. Rates are raw (not shrunk) since shrinkage toward a
position prior has to be fitted on the training seasons. That belongs in the
model, which gets the minutes columns for it. With very few covered minutes a
rate can be extreme (one shot in one minute is 90 per 90).

Understat xG is not yet rescaled per season, although its level drifts upward
against goals (see "Which source each column comes from" in DATA_PIPELINE.md;
the affected columns are `SCALE_PER_SEASON` in `column_map.py`). A planned fix is share-of-team features (player npxG ÷ team
npxG over the window), where league-wide drift cancels out.

### Points — `points.py`

Built in the pipeline but not yet used by any model.

| Feature | Description | Crosses seasons | Missing value |
| --- | --- | --- | --- |
| `rolling_points_per_fixture_{3,5}` | FPL points per fixture, last 3/5 player-GWs | yes | 0 |

### Rejected

Tested and left out, so they don't need to be tried again without a new
reason.

| Feature | Model | Why |
| --- | --- | --- |
| `minutes_std_5`, squad rank / share in position | minutes | No gain on their own |
| GW number, rest days | minutes | Small gain alone, nothing on top of the other features |
| Streaks, EWM minutes | minutes | Redundant once last-GW and long-history features are in |
| Raw transfer counts, share of the GW's transfers | minutes | Nothing on top of `transfers_in_pct` |
| Kickoff weekday / hour / midweek | minutes | No consistent gain |
| `rolling_starts_per_fixture_{3,5}` | minutes, appearance | No CV gain (still built) |
| `understat_xg`, `understat_open_play_xg`, `understat_penalty_xg`, `whoscored_big_chances`, `whoscored_big_chances_missed` | goals | Duplicates of `npxg` / `penalties_taken` (Spearman ρ ≥ 0.9); big chances also drift in labelling |
| `whoscored_shots_on_target`, `_off_target`, `_blocked`, `whoscored_headed_shots`, `whoscored_dribbles_won` | goals | Parts or near-duplicates of `shots`, `headed_xg`, `dribbles_attempted` |
| `whoscored_dribbles_attempted`, `understat_xg_buildup`, `whoscored_direct_free_kick_shots` | goals | Repeat well season to season but barely predict next season's goals but may still suit the xA model |
| `goals_scored` history | goals | The target is xG, so past goals beyond xG can't reach the prediction |
| Exponentially weighted xG (half-life 10–38 GWs) | goals | No better than a flat 38-GW window for the shrunk-xG baseline |
| Share of fixtures with 60+ minutes, last 3/5 | appearance | No CV gain; built only in the notebook |
| Sub-appearance rate (appeared, didn't start), last 3/5 | appearance | No CV gain; built only in the notebook |

## Features per model

### Minutes (expected minutes, regression)

Target: fixture `minutes`, including zeros.
Status: features chosen in the minutes-window experiments, plus
`position_id`, which helped in all 4 folds when tested later (CV RMSE −0.09).
Listed in `get_playing_time_features()` in `models/feature_sets.py`. Trained
and tuned by `models/train_minutes_model.py`.

| Group | Features |
| --- | --- |
| Player | `position_id` |
| Rolling history | `rolling_fixture_count_{3,5}`, `rolling_minutes_per_fixture_{3,5}`, `rolling_appearances_per_fixture_{3,5}` |
| Last GW | `minutes_last_gw`, `started_last_gw` |
| Long history | `minutes_per_fixture_10`, `season_minutes_per_fixture` |
| Discipline | `red_last_gw`, `reds_last_3`, `yellow_ban`, `season_yellows` |
| Market | `price`, `price_change`, `log_selected`, `net_transfers_pct`, `transfers_in_pct`, `transfers_out_pct` |

CV on 2021–2024: HGB RMSE 22.35 ± 1.69 (MAE 13.54), rolling-3 baseline 25.80.
A 40-trial random search over the HGB hyperparameters found almost nothing
over the untuned setup (22.35 vs 22.37); see
`reports/experiments/minutes/minutes_hgb_tuned_search.csv`. The best trial is
kept (`minutes_hgb_tuned.json`) because it has early stopping off, so it is
fully determined by the season folds.

Test season 2025:

| Model | RMSE | MAE |
| --- | --- | --- |
| HGB, tuned (kept) | 20.35 | 11.72 |
| HGB, untuned reference | 20.38 | 11.76 |
| Rolling-3 baseline | 24.09 | 11.80 |

The model is trained on squared error, so it predicts the mean, which the
expected-points calculation needs. That is why it beats the baseline by much
more on RMSE than on MAE.

### Starts / appearance points (classification)

Target: appearance class from minutes (0 → 0, 1–59 → 1, 60+ → 2), which
equals the appearance points. Expected appearance points (xAP) =
P(class 1) + 2 · P(class 2).
Status: explored in `notebooks/appearance_classifier_experiments.ipynb`;
trained and tuned by `models/train_appearance_model.py`, results in
`reports/experiments/appearance/`.

Features: the same 21 as the minutes model. Of the classifier-specific
candidates only `position_id` helped (log loss −0.006, all 4 folds); it was
then added to the minutes model too.

| Model | CV log loss | CV xAP MAE | 2025 log loss | 2025 xAP MAE |
| --- | --- | --- | --- | --- |
| HGB, 21 features | 0.462 | 0.315 | 0.412 | 0.272 |
| Baseline: rolling class shares, last 5 | 0.603 | 0.480 | 0.570 | 0.449 |
| Baseline: overall class shares | 0.932 | 0.840 | 0.917 | 0.820 |

P(60+) is well calibrated. P(1–59) is slightly under-predicted (by 2–5
points between 10 % and 60 %).

### Expected goals

Target: Understat xG per 90 on played fixtures (Poisson loss, sample weight
minutes / 90), converted to goals afterwards with the position's training
goals/xG ratio. Decided on goals deviance, with xG deviance as the less noisy
second check.
Status: experiment in `notebooks/goals_experiments.ipynb`. Candidate features
are the `_38` / `_10` attacking features, `rolling_penalties_taken_38` and
`position_id`. Baseline to beat: the player's xG per 90 over the last 20
player-GWs, shrunk toward the position rate.

### Expected assists

Status: not started.

### Defensive contributions (DEFCON)

Status: not started.

### Clean sheet

Status: not started.

### Bonus

Status: not started.

### Direct points baseline

Target: fixture `total_points`.
Features: `get_baseline_features()` in `models/feature_sets.py`.
