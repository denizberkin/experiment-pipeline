from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from eval_pipeline.core.config import ExperimentConfig
from eval_pipeline.components.trackers.utils import LoggedRecord, is_relative_to
from eval_pipeline.interfaces.tracking import ExperimentTracker
from eval_pipeline.registry import register_component

if TYPE_CHECKING:
    from eval_pipeline.core.context import ExperimentPaths


@register_component("local", category="tracking")
class LocalExperimentTracker(ExperimentTracker):
    def start(self, config: ExperimentConfig, paths: ExperimentPaths) -> None:
        self.config = config
        self.paths = paths
        self.metrics_log = paths.logs_dir / "metrics.jsonl"
        self.losses_log = paths.logs_dir / "losses.jsonl"
        self.resolved_config_path = paths.experiment_dir / "config.resolved.json"
        self.source_config_path = paths.experiment_dir / f"config.source{config.config_path.suffix}"
        self._prepare_dirs()
        self.log_config(config)

    def log_config(self, config: ExperimentConfig) -> None:
        self.resolved_config_path.write_text(
            json.dumps(config.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        if config.config_path.exists():
            shutil.copy2(config.config_path, self.source_config_path)

    def log_metric(self, name: str, value: Any, *, step: int | None = None, stage: str | None = None) -> None:
        self._append_record(self.metrics_log, LoggedRecord("metric", name, value, step=step, stage=stage))

    def log_loss(self, name: str, value: Any, *, step: int | None = None, stage: str | None = None) -> None:
        self._append_record(self.losses_log, LoggedRecord("loss", name, value, step=step, stage=stage))

    def log_artifact(self, path: str | Path, *, artifact_path: str | None = None) -> Path | None:
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"Artifact does not exist: {source}")

        # avoid duplicate artifact logging
        artifacts_dir = Path(self.paths.artifacts_dir).resolve()
        if is_relative_to(source, artifacts_dir):
            return source

        target_dir = artifacts_dir / artifact_path if artifact_path else artifacts_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        target = target_dir / source.name
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
        return target

    def log_model(self, model: Any, *, name: str = "model") -> Path | None:
        model_path = Path(model).expanduser() if isinstance(model, str | Path) else None
        if model_path is not None and model_path.exists():
            return self.log_artifact(model_path, artifact_path="models")

        models_dir = self.paths.artifacts_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        target = models_dir / f"{name}.pkl"
        with target.open("wb") as handle:
            pickle.dump(model, handle)
        return target

    def _prepare_dirs(self) -> None:
        # ``resume = true`` is set by a caller that is continuing a run from one of its
        # own checkpoints (train_task3_audit.py); the artifacts it finds there are the
        # ones it is about to extend, not a second run's to be merged with.
        if self._has_results() and not bool(self.params.get("resume", False)):
            raise FileExistsError(
                f"Experiment output already exists: {self.paths.experiment_dir}. "
                "Choose a unique [experiment].name or archive the existing output."
            )
        self.paths.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)

    def _has_results(self) -> bool:
        """Whether the output directory holds anything worth protecting.

        The point of refusing to reuse a directory is that two runs must never
        merge their artifacts. A run that died before producing any leaves only
        config copies and two empty directories, and blocking the retry on that
        buys nothing - it just makes every crash cost an edit to the config.
        """
        return any(
            directory.is_dir() and any(directory.iterdir())
            for directory in (self.paths.artifacts_dir, self.paths.logs_dir)
        )

    def _append_record(self, path: Path, record: LoggedRecord) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), sort_keys=True))
            handle.write("\n")
