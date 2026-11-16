"""Data access, type coercion, validation, and splitting.

`coerce_features` is the one function that prepares features. Training, the API, batch
scoring, and the drift monitor all call it. This prevents training/serving skew.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn_ml.config import Config, DataConfig

MISSING = "__missing__"


class DataValidationError(ValueError):
    pass


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_file(path: str | Path, url: str | None, sha256: str | None) -> Path:
    """Download a file if it is absent. Always verify the checksum if one is given."""
    path = Path(path)
    if not path.exists():
        if not url:
            raise FileNotFoundError(f"{path} not found and no url is configured")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)  # noqa: S310 - URL comes from our config
    if sha256:
        actual = sha256_of(path)
        if actual != sha256:
            raise DataValidationError(
                f"Checksum mismatch for {path}: expected {sha256}, got {actual}"
            )
    return path


def ensure_data(cfg: DataConfig) -> Path:
    return ensure_file(cfg.path, cfg.url, cfg.sha256)


def coerce_features(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Return only the model features, with stable dtypes.

    Numeric columns become float (text that is not a number becomes NaN).
    Categorical columns become Python strings; a missing value becomes "__missing__".
    """
    missing_cols = [c for c in cfg.features if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing feature columns: {missing_cols}")
    out = pd.DataFrame(index=df.index)
    for col in cfg.numeric_names:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in cfg.categorical:
        s = df[col]
        out[col] = s.where(s.notna(), MISSING).astype(str).astype(object)
    return out


def make_target(df: pd.DataFrame, cfg: DataConfig) -> np.ndarray:
    labels = df[cfg.target].astype(str)
    bad = ~labels.isin([cfg.positive_label, cfg.negative_label])
    if bad.any():
        raise DataValidationError(
            f"Target has unexpected values: {sorted(labels[bad].unique())[:5]}"
        )
    return (labels == cfg.positive_label).to_numpy().astype(int)


def validate_features(X: pd.DataFrame, cfg: DataConfig) -> None:
    """Batch-level checks with pandera. Raise DataValidationError with all failures."""
    import pandera.pandas as pa

    max_null = cfg.max_null_fraction
    columns: dict[str, pa.Column] = {}
    for name, spec in cfg.numeric.items():
        checks = [
            pa.Check(
                lambda s, m=max_null: s.isna().mean() <= m,
                error=f"null fraction > {max_null}",
                ignore_na=False,
            )
        ]
        if spec and spec.min is not None:
            checks.append(pa.Check.ge(spec.min))
        if spec and spec.max is not None:
            checks.append(pa.Check.le(spec.max))
        columns[name] = pa.Column(float, checks=checks, nullable=True)
    for name in cfg.categorical:
        columns[name] = pa.Column(
            object,
            checks=[
                pa.Check(
                    lambda s, m=cfg.max_cardinality: s.nunique() <= m,
                    error=f"cardinality > {cfg.max_cardinality}",
                ),
                pa.Check(
                    lambda s, m=max_null: (s == MISSING).mean() <= m,
                    error=f"missing fraction > {max_null}",
                ),
            ],
        )
    schema = pa.DataFrameSchema(columns, strict=True)
    try:
        schema.validate(X, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases[["column", "check", "failure_case"]].drop_duplicates(
            ["column", "check"]
        )
        raise DataValidationError(
            "Data validation failed:\n" + cases.to_string(index=False)
        ) from exc


def load_dataset(cfg: Config) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Return (features, target, raw frame) after validation."""
    path = ensure_data(cfg.data)
    raw = pd.read_csv(path)
    if len(raw) == 0:
        raise DataValidationError("Dataset is empty")
    idc = cfg.data.id_column
    if idc and raw[idc].duplicated().any():
        raise DataValidationError(f"Duplicate values in id column {idc}")
    X = coerce_features(raw, cfg.data)
    validate_features(X, cfg.data)
    y = make_target(raw, cfg.data)
    return X, y, raw


def split_indices(
    y: np.ndarray, cfg: Config, raw: pd.DataFrame | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train / validation / test split. The test part is used one time only.

    random: stratified.
    time  : oldest rows = train, then validation, newest rows = test. This shows how the
            model performs on the future, which a random split cannot show.
    """
    idx = np.arange(len(y))
    if cfg.split.strategy == "time":
        col = cfg.split.time_column
        if raw is None or not col or col not in raw.columns:
            raise DataValidationError("split.strategy=time needs split.time_column in the data")
        order = np.argsort(pd.to_datetime(raw[col]).to_numpy(), kind="stable")
        n_test = int(round(len(y) * cfg.split.test_size))
        n_val = int(round(len(y) * cfg.split.val_size))
        n_train = len(y) - n_val - n_test
        parts = order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]
        if any(len(np.unique(y[p])) < 2 for p in parts):
            raise DataValidationError("A time split part has only one class")
        return tuple(np.sort(p) for p in parts)
    rest, test = train_test_split(
        idx, test_size=cfg.split.test_size, stratify=y, random_state=cfg.seed
    )
    val_fraction = cfg.split.val_size / (1.0 - cfg.split.test_size)
    train, val = train_test_split(
        rest, test_size=val_fraction, stratify=y[rest], random_state=cfg.seed
    )
    return np.sort(train), np.sort(val), np.sort(test)
