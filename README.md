# fpl-ml

A machine-learning project for predicting Fantasy Premier League (FPL) player
points. The project is designed to combine football-specific predictions such as
minutes, goals, assists, and clean sheets into an expected-points estimate.


## Project layout

- `src/fpl_ml/data/` — ingestion, preprocessing, and feature generation
- `src/fpl_ml/models/` — model feature sets and training code
- `notebooks/` — exploratory analysis and model experiments
- `project_spec.md` — project goals, model decomposition, and roadmap
- `DATA_PIPELINE.md` — details on feature construction and leakage prevention
- `FEATURES.md` — feature catalog and the features each model uses
