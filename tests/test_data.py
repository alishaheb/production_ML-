import numpy as np
import pandas as pd
import pytest

from churn_ml.data import (
    MISSING,
    DataValidationError,
    coerce_features,
    load_dataset,
    make_target,
    split_indices,
    validate_features,
)
from tests.conftest import make_frame


def test_coerce_gives_stable_types(cfg):
    df = pd.DataFrame({"age": ["30", "bad"], "spend": [1, None],
                       "plan": ["pro", None], "region": ["north", "south"]})
    X = coerce_features(df, cfg.data)
    assert X["age"].dtype == "float64" and np.isnan(X["age"][1])
    assert X["plan"].tolist() == ["pro", MISSING]
    assert list(X.columns) == cfg.data.features


def test_missing_column_is_refused(cfg):
    with pytest.raises(DataValidationError, match="Missing feature columns"):
        coerce_features(pd.DataFrame({"age": [1]}), cfg.data)


def test_out_of_range_is_refused(cfg):
    df = make_frame(200)
    df.loc[0, "age"] = -5
    with pytest.raises(DataValidationError, match="age"):
        validate_features(coerce_features(df, cfg.data), cfg.data)


def test_too_many_nulls_is_refused(cfg):
    df = make_frame(200)
    df.loc[:50, "spend"] = np.nan
    with pytest.raises(DataValidationError, match="spend"):
        validate_features(coerce_features(df, cfg.data), cfg.data)


def test_bad_target_is_refused(cfg):
    df = make_frame(50)
    df.loc[0, "label"] = "maybe"
    with pytest.raises(DataValidationError, match="unexpected"):
        make_target(df, cfg.data)


def test_split_is_disjoint_stratified_and_repeatable(cfg):
    _, y, _ = load_dataset(cfg)
    a = split_indices(y, cfg)
    b = split_indices(y, cfg)
    assert all((x == z).all() for x, z in zip(a, b, strict=True))
    train, val, test = map(set, a)
    assert not (train & val or train & test or val & test)
    assert sum(map(len, a)) == len(y)
    assert all(abs(y[part].mean() - y.mean()) < 0.02 for part in a)
