"""Counterfactual explanations: the smallest change that changes the model decision.

Only features in `explain.actionable` can change, and only to the listed values.
Search = all combinations of 1 change, then 2 changes, ... (exhaustive; the actionable
set is small).

This is a statement about the MODEL: "the score becomes lower than the threshold if these
inputs are different". It does not show that the change will keep a real customer. For
that you need an experiment (see uplift.py).
"""

from __future__ import annotations

from itertools import combinations, product

import pandas as pd


def find_counterfactuals(predictor, row: pd.DataFrame, max_changes: int = 2,
                         max_results: int = 3) -> dict:
    """`row` = one prepared instance. Returns options that bring p below the threshold."""
    actionable = predictor.bundle.get("actionable", {})
    p0 = float(predictor.predict_proba(row)[0])
    result = {"probability": p0, "threshold": predictor.threshold, "options": []}
    if p0 < predictor.threshold or not actionable:
        return result
    current = row.iloc[0]
    for k in range(1, max_changes + 1):
        candidates, changes = [], []
        for feats in combinations(actionable, k):
            pools = [[v for v in actionable[f] if v != current[f]] for f in feats]
            for values in product(*pools):
                new = current.copy()
                for f, v in zip(feats, values, strict=True):
                    new[f] = v
                candidates.append(new)
                changes.append([{"feature": f, "from": current[f], "to": v}
                                for f, v in zip(feats, values, strict=True)])
        if not candidates:
            continue
        frame = pd.DataFrame(candidates, columns=row.columns).astype(row.dtypes.to_dict())
        probs = predictor.predict_proba(frame)
        hits = sorted((float(p), c) for p, c in zip(probs, changes, strict=True)
                      if p < predictor.threshold)
        if hits:   # smallest number of changes found: stop here
            result["options"] = [{"changes": c, "probability": p}
                                 for p, c in hits[:max_results]]
            break
    return result
