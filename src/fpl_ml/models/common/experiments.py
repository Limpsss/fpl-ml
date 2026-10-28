import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENTS_DIR = Path("reports/experiments")


@dataclass
class ExperimentResult:
    run_id: str
    model_name: str
    target: str
    feature_cols: list[str]
    params: dict[str, object]
    # Season-fold CV summary (see common/cv.py), and the same for a simple baseline
    cv: dict[str, object] = field(default_factory=dict)
    baseline_cv: dict[str, object] = field(default_factory=dict)
    # Filled only when the model is scored on the held-out test season
    test_season_start: int | None = None
    test: dict[str, float] = field(default_factory=dict)
    baseline_test: dict[str, float] = field(default_factory=dict)
    notes: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def experiment_path(model_dir: str, run_id: str) -> Path:
    return EXPERIMENTS_DIR / model_dir / f"{run_id}.json"


def save_experiment(experiment: ExperimentResult, model_dir: str) -> Path:
    path = experiment_path(model_dir, experiment.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(asdict(experiment), file, indent=2, sort_keys=True)
    return path


def load_experiment(model_dir: str, run_id: str) -> ExperimentResult:
    with experiment_path(model_dir, run_id).open(encoding="utf-8") as file:
        return ExperimentResult(**json.load(file))
