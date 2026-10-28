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

Columns from `player_data.csv` that are used as they are, without a feature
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

"Started" uses `starts_proxy` (minutes ≥ 46), because FPL's own `starts`
column is missing before 2022-23 GW16. The proxy matches `starts` on 98.6 %
of the rows where both exist.

The rolling features are 0-filled when there is no history; a
`rolling_fixture_count_n` of 0 marks those rows. Keeping NaN instead made no
difference for HGB and was worse for the random forest (notebook
`minutes_window_experiments.ipynb`, section F).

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

Not shifted: each row holds the values going *into* this GW, which are known
at its deadline. The notebook checked this with red cards: the sell-off of a
red-carded player shows up one GW after the red card, not in the same GW.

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

In progress: not yet in `FEATURE_GROUPS`. More attacking stats (goals,
assists, shots, big chances) to be added.

| Feature | Description | Crosses seasons | Missing value |
| --- | --- | --- | --- |
| `rolling_xG_per90_{3,5}` | xG per 90, last 3/5 player-GWs | yes | NaN (no xG-tracked GW in the window); 0 if tracked but no minutes |
| `rolling_xA_per90_{3,5}` | xA per 90, last 3/5 player-GWs | yes | NaN (no xG-tracked GW in the window); 0 if tracked but no minutes |

xG and xA are only recorded from 2022-23 GW16, so the rates divide by the
minutes played in xG-tracked fixtures only. A window that spans the start of
tracking is then not diluted by untracked minutes. Every row before 2022-23
GW17 is NaN.

### Points — `points.py`

In progress: not yet in `FEATURE_GROUPS`.

| Feature | Description | Crosses seasons | Missing value |
| --- | --- | --- | --- |
| `rolling_points_per_fixture_{3,5}` | FPL points per fixture, last 3/5 player-GWs | yes | 0 |

### Rejected

Tested and left out, so they don't need to be tried again without a new
reason.

| Feature | Model | Why |
| --- | --- | --- |
| `xP` (FPL expected points) | minutes | Leaks: it already drops in the GW of a red card, so some values were recorded after the match |
| `minutes_std_5`, squad rank / share in position | minutes | No gain on their own |
| GW number, rest days | minutes | Small gain alone, nothing on top of the other features |
| Streaks, EWM minutes | minutes | Redundant once last-GW and long-history features are in |
| Raw transfer counts, share of the GW's transfers | minutes | Nothing on top of `transfers_in_pct` |
| Kickoff weekday / hour / midweek | minutes | No consistent gain |
| `rolling_starts_per_fixture_{3,5}` | minutes, appearance | No CV gain (still built) |
| Share of fixtures with 60+ minutes, last 3/5 | appearance | No CV gain; built only in the notebook |
| Sub-appearance rate (appeared, didn't start), last 3/5 | appearance | No CV gain; built only in the notebook |

## Features per model

### Minutes (expected minutes, regression)

Target: fixture `minutes`, including zeros.
Status: features chosen in `notebooks/minutes_window_experiments.ipynb`
(section E), plus `position_id`, which helped in all 4 folds when tested
later (CV RMSE −0.09). Listed in `get_playing_time_features()` in
`models/feature_sets.py`. Trained and tuned by `models/train_playing_time.py`.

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
Status: experiment in `notebooks/appearance_classifier_experiments.ipynb`; not
yet in a training script.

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

Status: not started.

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
