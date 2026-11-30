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
