# FPL Expected Points Prediction

Machine learning system for predicting a player's expected FPL points for a
given gameweek by decomposing the prediction into several football-specific
submodels.

The project starts as an ML MVP and can later be expanded into a production-
style MLOps system and, eventually, an agentic FPL intelligence system.

---

## 1. Project Goal

Predict:

> Expected FPL points for player X in gameweek Y

Instead of training one black-box model directly on FPL points, the system
decomposes the problem into several components that correspond to the events
that generate FPL points.

### Core prediction components

Potential submodels:

- Expected minutes
- Expected goals (xG)
- Expected assists (xA)
- Expected defensive contributions (DEFCON)
- Expected clean-sheet probability
- Expected bonus points
- Expected cards
- Expected goals conceded
- Other components where useful

These predictions are then combined into a final:

`expected_fpl_points`

The exact decomposition should be treated as an experiment. Components can be
added, removed, or replaced based on validation performance.

---

# 2. Development Roadmap

The project is intentionally divided into stages.

### Phase 1 — ML MVP

Build a working end-to-end prediction system.

```
Raw data
   ↓
Data processing
   ↓
Feature engineering
   ↓
Individual prediction models
   ├── Expected minutes
   ├── xG
   ├── xA
   ├── DEFCON
   └── Other components
   ↓
FPL points calculation / combination
   ↓
Final expected points
```

### Phase 2 — Model improvement

Improve:

* Feature engineering
* Model selection
* Hyperparameter tuning
* Temporal validation
* Feature selection
* Error analysis
* Calibration
* Ensemble methods

### Phase 3 — MLOps

Turn the project into a reproducible ML system.

Add:

* Automated tests
* Configuration management
* Logging
* Experiment tracking
* MLflow
* Model versioning
* Data validation
* Pipeline orchestration
* Reproducible training
* Model registry
* Automated evaluation

### Phase 4 — Prediction service

Expose the model through an API.

Example:

```
GET /predict/{player_id}?gameweek=12

Response:

{
  "player": "Example Player",
  "gameweek": 12,
  "expected_points": 6.4,
  "expected_minutes": 82,
  "expected_goals": 0.42,
  "expected_assists": 0.31,
  "expected_defcon": 7.8
}
```

### Phase 5 — FPL decision-support system

Use predictions to answer higher-level questions:

* Which players are underpriced?
* Which transfers have the highest expected value?
* Who should I captain?
* Which players should I avoid?
* What is the expected value of a transfer?
* How does the predicted squad compare with my current squad?

### Phase 6 — Agentic FPL intelligence

Add an AI agent capable of gathering and interpreting information.

The agent can use:

* FPL data
* The prediction models
* Fixture data
* X/Twitter
* News
* Press conferences
* Injury reports
* Player statistics

The agent can investigate:

"What has changed since yesterday that could affect FPL player
predictions?"

The agent should produce a daily FPL intelligence report including updates regarding injuries, semantics, and manager press conference updates.

# 3. Repository Structure
```
fpl-ml/
│
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── .env.example
├── config.toml
│
├── configs/
│   ├── data.toml
│   ├── features.toml
│   ├── models.toml
│   └── training.toml
│
├── data/
│   ├── raw/
│   │   ├── 2024-2025/
│   │   ├── 2025-2026/
│   │   └── ...
│   │
│   ├── interim/
│   │
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_experiments.ipynb
│   ├── 03_minutes_model.ipynb
│   ├── 04_xg_model.ipynb
│   ├── 05_xa_model.ipynb
│   ├── 06_defcon_model.ipynb
│   └── 07_fpl_points_model.ipynb
│
├── src/
│   └── fpl_ml/
│       │
│       ├── __init__.py
│       │
│       ├── data/
│       │   ├── download.py
│       │   ├── load.py
│       │   ├── process.py
│       │   └── validation.py
│       │
│       ├── features/
│       │   ├── build.py
│       │   ├── player.py
│       │   ├── fixtures.py
│       │   ├── form.py
│       │   └── rolling.py
│       │
│       ├── models/
│       │   ├── minutes.py
│       │   ├── xg.py
│       │   ├── xa.py
│       │   ├── defcon.py
│       │   ├── clean_sheet.py
│       │   ├── bonus.py
│       │   └── points.py
│       │
│       ├── training/
│       │   ├── train_minutes.py
│       │   ├── train_xg.py
│       │   ├── train_xa.py
│       │   ├── train_defcon.py
│       │   └── train_points.py
│       │
│       ├── prediction/
│       │   ├── predict_components.py
│       │   └── predict_points.py
│       │
│       └── evaluation/
│           ├── metrics.py
│           ├── evaluate.py
│           └── error_analysis.py
│
├── models/
│   ├── minutes/
│   ├── xg/
│   ├── xa/
│   ├── defcon/
│   └── points/
│
├── reports/
│   ├── figures/
│   └── experiments/
│
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_minutes.py
│   ├── test_xg.py
│   ├── test_xa.py
│   └── test_points.py
│
└── app/
    └── ...
```

# 4. Data Pipeline

The data pipeline should prevent future information from leaking into
historical predictions.

For every prediction:
```
                Gameweek N
                    │
                    ↓
        Information available
        BEFORE Gameweek N
                    │
                    ↓
             Feature creation
                    │
                    ↓
              Model prediction
                    │
                    ↓
           Actual GW N outcome
                    │
                    ↓
               Evaluation
```

This temporal separation is one of the most important aspects of the project.

For example, when predicting GW15, the model must not accidentally use:

* GW15 results
* GW15 points
* post-match statistics
* future player transfers
* future injuries
* future price changes

# 5. Feature Engineering
Features should be grouped by their source rather than having one giant
feature-generation script.

### Player features
Examples:

* Position
* Price
* Ownership
* Age
* Team
* Minutes
* Starts
* Substitute appearances

### Recent form
Examples:

* Points last 1/3/5 GWs
* xG last 5
* xA last 5
* Shots
* Key passes
* Goals
* Assists
* DEFCON

### Long-term performance
Examples:

* Season averages
* Previous-season averages
* Per-90 statistics
* Team-adjusted statistics

### Fixture features
Examples:

* Opponent strength
* Home/away
* Fixture difficulty
* Opponent xG
* Opponent xGA
* Double gameweek
* Blank gameweek

### Team features
Examples:

* Team xG
* Team xGA
* Possession
* Shots
* Clean-sheet rate
* Goals scored/conceded

# 6. Component Models

The core idea is to model the individual components of FPL scoring.

## 6.1 Expected Minutes
Question:

How many minutes is this player expected to play?

Potential target:

```minutes_next_gw```

Possible formulation:
```
P(start)
+
expected minutes if starting
+
expected minutes if substitute
```
This model is particularly important because a player cannot score FPL
points if they don't play.

## 6.2 Expected Goals

Predict:

```xG_next_gw```

Potential features:

* Recent xG
* Shots
* Shots in box
* Touches in box
* xG per 90
* Opponent defensive strength
* Home/away
* Team attacking strength
* Expected minutes

## 6.3 Expected Assists

Predict:

```xA_next_gw```

Potential features:

* xA
* Key passes
* Chances created
* Crosses
* Set pieces
* Team attacking strength
* Opponent defensive strength
* Expected minutes

## 6.4 Expected Defensive Contributions

Predict relevant defensive actions / DEFCON.

Possible targets:

```expected_defcon```

Potential features depend heavily on position (DEF, MID, ATT)

## 6.5 Clean Sheet

Predict:

```P(clean_sheet)```

Potential inputs:

* Team defensive strength
* Opponent attacking strength
* Home/away
* Expected goals conceded
* Expected minutes

## 6.6 Bonus

Bonus points are potentially more difficult because they depend on many
events and the BPS system.

This is more of an optional model.

Possible approaches:

* Predict expected bonus directly.
* Predict BPS first.
* Use a simpler historical baseline initially.

Not make mandatory for the MVP.

# 7. Combining the Models

The final prediction should combine the component predictions according to
the actual FPL scoring rules.

Conceptually:
```
Expected Minutes
       │
       ├─────────────┐
       ↓             │
Expected xG          │
       │             │
       ↓             │
Expected xA          │
       │             │
       ↓             │
Expected DEFCON      ├──→ FPL points calculation
       │             │
       ↓             │
Clean Sheet ─────────┤
       │             │
       ↓             │
Bonus ───────────────┤
                     ↓
             Expected FPL Points
```

### Approach A — Rule-based combination

Use the FPL scoring rules directly.

For example:
```
expected_goals × points_per_goal
+
expected_assists × points_per_assist
+
expected_clean_sheet × clean_sheet_points
+
expected_defcon_points
+
expected_bonus
+
appearance_points
...
```
### Approach B — Meta-model

Train a second model using the component predictions as inputs:
```
expected_minutes
expected_xG
expected_xA
expected_DEFCON
expected_clean_sheet
...
        ↓
   Meta-model
        ↓
expected FPL points
```

# 8. MVP Evaluation

The MVP should answer two different questions.

#### Component performance

Evaluate each model independently.

Examples:
```
Minutes
MAE
RMSE
Calibration

xG
MAE
RMSE

xA
MAE
RMSE

DEFCON
MAE
RMSE
```

#### Final FPL prediction

Evaluate:
```
MAE
RMSE
R²
```

But also test ranking performance.

For example:
```
Top 10 predicted players
vs
Top 10 actual players
```

Potential metrics:

* Spearman correlation
* Rank correlation
* Top-K precision
* Top-K recall

The ranking metrics are particularly relevant because FPL decisions are
often about choosing between players rather than predicting an exact number
of points.

# 9. Baselines
