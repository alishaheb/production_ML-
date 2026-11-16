"""Quality gate: refuse a model that is worse than the baseline.

    python -m churn_ml.gate --candidate reports/metrics.json --baseline baselines/metrics.json

Exit code 1 = refused. Use it in CI and before promotion.
The tolerances are in `gate` in the config. They must be larger than the noise between
runs; `python -m churn_ml.robustness` measures that noise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def champion_metrics(results: dict) -> dict[str, float]:
    m = results["test"]["models"][results["champion"]["name"]]
    return {k: v["value"] for k, v in m.items()}


def compare(candidate: dict[str, float], baseline: dict[str, float] | None, gate: dict) -> dict:
    checks = [{
        "check": "ece <= max_ece", "candidate": candidate["ece"], "limit": gate["max_ece"],
        "passed": candidate["ece"] <= gate["max_ece"],
    }]
    if baseline is not None:
        auc_limit = baseline["roc_auc"] - gate["max_auc_drop"]
        ll_limit = baseline["log_loss"] + gate["max_log_loss_increase"]
        checks += [
            {"check": "roc_auc >= baseline - max_auc_drop", "candidate": candidate["roc_auc"],
             "limit": auc_limit, "passed": candidate["roc_auc"] >= auc_limit},
            {"check": "log_loss <= baseline + max_log_loss_increase",
             "candidate": candidate["log_loss"], "limit": ll_limit,
             "passed": candidate["log_loss"] <= ll_limit},
        ]
    return {"passed": all(c["passed"] for c in checks), "has_baseline": baseline is not None,
            "checks": checks}


def main(argv: list[str] | None = None) -> int:
    from churn_ml.config import load_config

    parser = argparse.ArgumentParser(description="Quality gate")
    parser.add_argument("--candidate", default="reports/metrics.json")
    parser.add_argument("--baseline", default="baselines/metrics.json")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args(argv)
    gate = load_config(args.config).gate.model_dump()
    candidate = champion_metrics(json.loads(Path(args.candidate).read_text()))
    base_path = Path(args.baseline)
    baseline = (champion_metrics(json.loads(base_path.read_text()))
                if base_path.exists() else None)
    result = compare(candidate, baseline, gate)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
