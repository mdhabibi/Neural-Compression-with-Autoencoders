"""Optional MLflow experiment tracking.

If MLflow is installed and tracking is enabled, each training run logs its
parameters, per-epoch metrics, the best checkpoint and the loss history. If
not, every call is a no-op, so training works without MLflow.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path


# Local SQLite store; recent MLflow versions no longer accept a plain folder.
DEFAULT_URI = "sqlite:///mlflow.db"


class Tracker:
    def __init__(self, enabled: bool, experiment: str, tracking_uri: str | None = None):
        self.mlflow = None
        if not enabled:
            return
        try:
            import mlflow
        except ImportError:
            print("mlflow not installed; tracking disabled (pip install -e '.[tracking]')")
            return
        mlflow.set_tracking_uri(tracking_uri or DEFAULT_URI)
        mlflow.set_experiment(experiment)
        self.mlflow = mlflow

    @contextmanager
    def run(self, name: str | None = None, params: dict | None = None, tags: dict | None = None):
        if self.mlflow is None:
            yield self
            return
        with self.mlflow.start_run(run_name=name, tags=tags):
            if params:
                self.mlflow.log_params(params)
            yield self

    def metrics(self, values: dict, step: int) -> None:
        if self.mlflow is not None:
            self.mlflow.log_metrics(values, step=step)

    def artifact(self, path: str | Path) -> None:
        if self.mlflow is not None and Path(path).exists():
            self.mlflow.log_artifact(str(path))
