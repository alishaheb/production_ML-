"""SHAP explanations for the fitted pipeline.

Units: all SHAP values are in LOG-ODDS of the positive class.
    logit(probability) = base_value + sum(contributions)        (local accuracy)

The model sees one-hot columns. We add the SHAP values of the one-hot columns that belong
to one original feature. This is valid because SHAP values are additive.

Tree model  : TreeExplainer, "tree_path_dependent" (exact for this value function, no
              background data necessary).
Linear model: LinearExplainer with the training mean as background. Then
              contribution_j = coef_j * (x_j - mean_j), which assumes independent features.

A SHAP value describes the MODEL. It is not a causal effect on the real outcome.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def encoded_feature_groups(prep, numeric: list[str], categorical: list[str]) -> list[str]:
    """For each encoded column, the name of the original feature."""
    groups = list(numeric)
    encoder = prep.named_transformers_["cat"]
    for name, cats in zip(categorical, encoder.categories_, strict=True):
        groups.extend([name] * len(cats))
    if len(groups) != len(prep.get_feature_names_out()):
        raise RuntimeError("Encoded column count does not agree with the feature groups")
    return groups


class ShapExplainer:
    def __init__(
        self,
        pipeline: Pipeline,
        numeric: list[str],
        categorical: list[str],
        background_mean: np.ndarray | None = None,
    ):
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        self.features = numeric + categorical
        self.groups = encoded_feature_groups(self.prep, numeric, categorical)
        self.encoded_names = [str(n) for n in self.prep.get_feature_names_out()]
        if hasattr(self.model, "booster_"):
            self.kind = "tree"
            self._explainer = shap.TreeExplainer(self.model.booster_)
        elif hasattr(self.model, "coef_"):
            if background_mean is None:
                raise ValueError("A linear model needs background_mean (encoded training mean)")
            self.kind = "linear"
            self._explainer = shap.LinearExplainer(self.model, background_mean.reshape(1, -1))
        else:
            raise TypeError(f"No SHAP explainer for {type(self.model).__name__}")
        self.base_value = float(np.ravel(self._explainer.expected_value)[-1])

    def encoded(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (encoded feature matrix, SHAP values per encoded column)."""
        Z = np.asarray(self.prep.transform(X[self.features]), dtype=float)
        values = self._explainer.shap_values(Z)
        if isinstance(values, list):       # older shap: one array per class
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:               # (rows, columns, classes)
            values = values[:, :, -1]
        return Z, values

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values per ORIGINAL feature (rows = instances), in log-odds."""
        _, values = self.encoded(X)
        grouped = pd.DataFrame(values, index=X.index).T.groupby(self.groups, sort=False).sum().T
        return grouped[self.features]

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        """Mean absolute SHAP value per original feature."""
        return self.explain(X).abs().mean().sort_values(ascending=False)
