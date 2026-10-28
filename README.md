# fpl-ml

A machine-learning project for predicting Fantasy Premier League (FPL) player
points. The project is designed to combine football-specific predictions such as
minutes, goals, assists, and clean sheets into an expected-points estimate.

## Requirements

- Python 3.11 or newer
- `pip`
- An internet connection to download historical data

The Python dependencies are declared in `pyproject.toml`. No API key or `.env`
file is currently required.

## Set up the environment

Run these commands from the repository root.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Check that the environment is active and the core libraries are installed:

```bash
python --version
python -c "import pandas, numpy, sklearn; print('Environment ready')"
```

To work with the notebooks, install JupyterLab as an optional dependency and
start it from the repository root:

```bash
python -m pip install jupyterlab
jupyter lab
```

## Download and prepare the data

The ingestion script downloads the seasons listed in
`src/fpl_ml/config.py` from the public Fantasy Premier League data repository.
Run all pipeline steps (download, preprocess, build features) with:

```bash
python -m fpl_ml.scripts.generate_data
```

The pipeline writes local data files to:

- `data/raw/` — downloaded season and gameweek data
- `data/processed/player_data.csv` — concatenated, sorted player-fixture data
- `data/features/features_master.csv` — player-fixture data with lagged
  features

These data directories are excluded from version control. If ingestion fails,
check your internet connection and retry; the script fetches remote data.

## Train and evaluate the current models

After building `features_master.csv`:

```bash
# Direct-points baseline
python -m fpl_ml.models.train

# Minutes model: tune on the 2021-2024 season folds, then score 2025 once
python -m fpl_ml.models.train_playing_time tune --n-iter 40
python -m fpl_ml.models.train_playing_time test
```

Cross-validation uses one fold per season (`VALID_SEASONS` in
`src/fpl_ml/models/common/cv.py`), each trained on all earlier seasons. The test
season (2025) is kept out of CV. Results are saved as JSON in
`reports/experiments/<model>/`; models are not saved to disk yet.

## Project layout

- `src/fpl_ml/data/` — ingestion, preprocessing, and feature generation
- `src/fpl_ml/models/` — model feature sets and training code
- `notebooks/` — exploratory analysis and model experiments
- `project_spec.md` — project goals, model decomposition, and roadmap
- `DATA_PIPELINE.md` — details on feature construction and leakage prevention
- `FEATURES.md` — feature catalog and the features each model uses

Start with `notebooks/exploration.ipynb` to inspect the data, then use the
modeling code and `project_spec.md` to guide the next prediction component.
