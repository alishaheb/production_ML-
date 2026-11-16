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
    strategy: Literal["random", "time"] = "random"
    time_column: str | None = None      # necessary for strategy "time"
    val_size: float = 0.2
    test_size: float = 0.2


class ModelConfig(_Strict):
    # LightGBM only. +1 = prediction must not decrease when the feature increases, -1 = the
    # opposite. This is a domain assumption. Numeric features only.
    monotone: dict[str, Literal[-1, 1]] = Field(default_factory=dict)


class ConformalConfig(_Strict):
    alpha: float = 0.1                  # target coverage = 1 - alpha


class ExplainConfig(_Strict):
    groups: dict[str, list[str]] = Field(default_factory=dict)
    actionable: dict[str, list[str]] = Field(default_factory=dict)
    interaction_sample: int = 500


class BusinessConfig(_Strict):
    """ASSUMPTIONS for the profit report. Replace them with your real numbers."""
    value_retained: float = 500.0       # value of one good outcome (a customer who stays)
    offer_cost: float = 50.0            # cost of one retention offer
    offer_success_rate: float = 0.3     # fraction of real churners that the offer keeps


class GateConfig(_Strict):
    max_auc_drop: float = 0.01
    max_log_loss_increase: float = 0.01
    max_ece: float = 0.05


class UpliftConfig(_Strict):
    """Randomised campaign data. Features = data.numeric + data.categorical."""
    path: str | None = None
    url: str | None = None
    sha256: str | None = None
    treatment: str = "treated"
    treated_value: str = "1"
    outcome: str = "churned"
    outcome_positive: str = "1"
    outcome_is_good: bool = False       # churn = bad outcome; purchase = good outcome
    true_effect_column: str | None = None   # simulated data only
    folds: int = 5
    target_fraction: float = 0.3
    background_rows: int = 100
    params: dict = Field(default_factory=lambda: {
        "n_estimators": 150, "learning_rate": 0.03, "num_leaves": 6,
        "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 5.0})


class SurvivalConfig(_Strict):
    duration: str | None = None         # column with time under observation
    exclude: list[str] = Field(default_factory=list)   # features that leak the duration
    horizons: list[float] = Field(default_factory=lambda: [12.0, 24.0])
    alpha: float = 0.1                  # ridge penalty


class SearchConfig(_Strict):
    cv_folds: int = 5
    lightgbm_iter: int = 30
    n_jobs: int = 2


class SelectionConfig(_Strict):
    rule: str = "one_se"


class ThresholdConfig(_Strict):
    policy: Literal["max_f1", "min_cost", "max_profit"] = "max_f1"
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
    model: ModelConfig = ModelConfig()
    calibration: Literal["none", "sigmoid"] = "none"
    conformal: ConformalConfig = ConformalConfig()
    explain: ExplainConfig = ExplainConfig()
    business: BusinessConfig = BusinessConfig()
    gate: GateConfig = GateConfig()
    survival: SurvivalConfig = SurvivalConfig()
    uplift: UpliftConfig = UpliftConfig()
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


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply `a.b.c=value` overrides (value is YAML). Example: selection.rule=lightgbm"""
    data = cfg.model_dump()
    for item in overrides:
        key, _, raw = item.partition("=")
        node = data
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = yaml.safe_load(raw)
    return Config.model_validate(data)
