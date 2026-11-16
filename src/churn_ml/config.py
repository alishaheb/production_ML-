"""Typed configuration. One YAML file controls the full system."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NumericSpec(_Strict):
    min: float | None = None
    max: float | None = None


class DataConfig(_Strict):
    path: str
    url: str | None = None
    sha256: str | None = None
    id_column: str | None = None
    target: str
    positive_label: str
    negative_label: str
    max_null_fraction: float = 0.05
    max_cardinality: int = 50
    numeric: dict[str, NumericSpec | None]
    categorical: list[str]

    @property
    def numeric_names(self) -> list[str]:
        return list(self.numeric)

    @property
    def features(self) -> list[str]:
        return self.numeric_names + self.categorical


class SplitConfig(_Strict):
    val_size: float = 0.2
    test_size: float = 0.2


class SearchConfig(_Strict):
    cv_folds: int = 5
    lightgbm_iter: int = 30
    n_jobs: int = 2


class SelectionConfig(_Strict):
    rule: str = "one_se"


class ThresholdConfig(_Strict):
    policy: Literal["max_f1", "min_cost"] = "max_f1"
    fn_cost: float = 5.0
    fp_cost: float = 1.0


class EvaluationConfig(_Strict):
    n_bootstrap: int = 2000
    ci: float = 0.95
    slices: list[str] = Field(default_factory=list)
    shap_sample: int = 2000


class MonitoringConfig(_Strict):
    psi_bins: int = 10
    psi_alert: float = 0.2
    min_samples: int = 300


class TrackingConfig(_Strict):
    enabled: bool = True
    uri: str = "sqlite:///mlflow.db"
    experiment: str = "default"


class PathsConfig(_Strict):
    models: str = "models"
    reports: str = "reports"


class Config(_Strict):
    project: str
    seed: int = 42
    data: DataConfig
    split: SplitConfig = SplitConfig()
    search: SearchConfig = SearchConfig()
    selection: SelectionConfig = SelectionConfig()
    threshold: ThresholdConfig = ThresholdConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    tracking: TrackingConfig = TrackingConfig()
    paths: PathsConfig = PathsConfig()


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as fh:
        return Config.model_validate(yaml.safe_load(fh))
