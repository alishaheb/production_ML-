"""SHAP explanations for the fitted pipeline.

Units: all SHAP values are in LOG-ODDS of the positive class.
    logit(probability) = base_value + sum(contributions)        (local accuracy)

The model sees one-hot columns. We add the SHAP values of the one-hot columns that belong
to one original feature. This is valid because SHAP values are additive. For the same
reason we can add the values of related features into one GROUP (explain.groups). The
split of credit inside a group of correlated features is not reliable; the group total is
more stable.

Tree model  : TreeExplainer, "tree_path_dependent" (exact for this value function, no
              background data necessary). Interaction values are available.
Linear model: LinearExplainer with the training mean as background. Then
              contribution_j = coef_j * (x_j - mean_j), which assumes independent features.
              A linear model has no interactions.

`scale` and `shift` come from Platt calibration (see calibrate.py).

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


def apply_groups(contrib: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Replace the member columns of each group with one column = their sum."""
    out = contrib.copy()
    for name, members in groups.items():
        present = [m for m in members if m in out.columns]
        if present:
            out[name] = out[present].sum(axis=1)
            out = out.drop(columns=present)
    return out


class ShapExplainer:
    def __init__(
        self,
        pipeline: Pipeline,
        numeric: list[str],
        categorical: list[str],
        background_mean: np.ndarray | None = None,
        scale: float = 1.0,
        shift: float = 0.0,
    ):
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        self.features = numeric + categorical
        self.groups = encoded_feature_groups(self.prep, numeric, categorical)
        self.encoded_names = [str(n) for n in self.prep.get_feature_names_out()]
        self.scale = scale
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
        self.base_value = scale * float(np.ravel(self._explainer.expected_value)[-1]) + shift

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.prep.transform(X[self.features]), dtype=float)

    def encoded(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (encoded feature matrix, SHAP values per encoded column)."""
        Z = self._transform(X)
        values = self._explainer.shap_values(Z)
        if isinstance(values, list):       # older shap: one array per class
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:               # (rows, columns, classes)
            values = values[:, :, -1]
        return Z, values * self.scale

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values per ORIGINAL feature (rows = instances), in log-odds."""
        _, values = self.encoded(X)
        grouped = pd.DataFrame(values, index=X.index).T.groupby(self.groups, sort=False).sum().T
        return grouped[self.features]

    def interactions(self, X: pd.DataFrame) -> pd.DataFrame | None:
        """Mean absolute SHAP interaction per pair of original features (tree models only).

        Cell (i, j), i != j = mean |phi_ij + phi_ji|: the part of the prediction that
        neither feature gives alone. The diagonal = mean |main effect|.
        """
        if self.kind != "tree":
            return None
        raw = np.asarray(self._explainer.shap_interaction_values(self._transform(X)))
        if raw.ndim == 4:
            raw = raw[..., -1]
        raw = raw * self.scale
        names = self.features
        index = {f: [i for i, g in enumerate(self.groups) if g == f] for f in names}
        out = pd.DataFrame(0.0, index=names, columns=names)
        for a_i, a in enumerate(names):
            for b in names[a_i:]:
                block = raw[:, index[a]][:, :, index[b]].sum(axis=(1, 2))
                if a != b:
                    block = block * 2   # phi_ab + phi_ba (the matrix is symmetric)
                out.loc[a, b] = out.loc[b, a] = float(np.abs(block).mean())
        return out
