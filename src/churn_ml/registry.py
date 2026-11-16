"""MLflow tracking and model registry with aliases.

Each training run registers a new model version with the alias `challenger`.
    python -m churn_ml.registry promote
compares challenger with the current `champion` (quality gate). If it passes, the alias
`champion` moves to the new version and its bundle is copied to models/champion/.
The API serves the bundle file, so it does not need the MLflow server at run time.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from churn_ml.config import Config, load_config
from churn_ml.gate import champion_metrics, compare

GATE_METRICS = ("roc_auc", "log_loss", "ece")


def log_run(cfg: Config, results: dict, pipe, X_tr, reports_dir: Path, bundle_path: Path):
    import mlflow
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(cfg.tracking.uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    champion = results["champion"]["name"]
    with mlflow.start_run(run_name=results["metadata"]["model_version"]):
        mlflow.set_tags({"champion": champion, "data_sha256": results["data"]["sha256"],
                         "selection_rule": cfg.selection.rule,
                         "calibration": cfg.calibration,
                         "monotone": json.dumps(cfg.model.monotone)})
        mlflow.log_params({"seed": cfg.seed, "threshold": results["threshold"]["value"],
                           **{f"{champion}.{k}": v for k, v in
                              results["candidates"][champion]["best_params"].items()}})
        for name, c in results["candidates"].items():
            mlflow.log_metric(f"cv_log_loss.{name}", c["cv_log_loss_mean"])
            mlflow.log_metric(f"cv_roc_auc.{name}", c["cv_roc_auc_mean"])
        for name, m in results["test"]["models"].items():
            for metric, v in m.items():
                mlflow.log_metric(f"test_{metric}.{name}", v["value"])
        for metric, value in champion_metrics(results).items():
            mlflow.log_metric(f"champion_{metric}", value)   # same names for every run
        mlflow.log_metric("conformal_coverage", results["test"]["conformal"]["coverage"])
        mlflow.log_artifacts(str(reports_dir), artifact_path="reports")
        mlflow.log_artifact(str(bundle_path), artifact_path="bundle")
        sample = X_tr.head(5)
        info = mlflow.sklearn.log_model(
            pipe, name="model", input_example=sample,
            signature=infer_signature(sample, pipe.predict_proba(sample)[:, 1]),
            registered_model_name=cfg.project,
            # The default "skops" format refuses LightGBM types. This is a pickle format:
            # load the model only from a tracking store that you control.
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        mlflow.MlflowClient().set_registered_model_alias(
            cfg.project, "challenger", info.registered_model_version)


def _version_metrics(client, version) -> dict[str, float]:
    run = client.get_run(version.run_id)
    return {m: run.data.metrics[f"champion_{m}"] for m in GATE_METRICS}


def promote(cfg: Config, force: bool = False) -> dict:
    import mlflow
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(cfg.tracking.uri)
    client = mlflow.MlflowClient()
    challenger = client.get_model_version_by_alias(cfg.project, "challenger")
    try:
        champion = client.get_model_version_by_alias(cfg.project, "champion")
    except MlflowException:
        champion = None
    if champion is not None and champion.version == challenger.version:
        return {"promoted": False, "reason": "challenger is already the champion",
                "version": challenger.version}
    result = compare(_version_metrics(client, challenger),
                     _version_metrics(client, champion) if champion else None,
                     cfg.gate.model_dump())
    result["challenger_version"] = challenger.version
    result["previous_champion_version"] = champion.version if champion else None
    if result["passed"] or force:
        client.set_registered_model_alias(cfg.project, "champion", challenger.version)
        target = Path(cfg.paths.models) / "champion"
        target.mkdir(parents=True, exist_ok=True)
        local = mlflow.artifacts.download_artifacts(
            run_id=challenger.run_id, artifact_path="bundle/model_bundle.joblib")
        shutil.copy(local, target / "model_bundle.joblib")
        result["promoted"] = True
        result["bundle"] = str(target / "model_bundle.joblib")
    else:
        result["promoted"] = False
    return result


def rollback(cfg: Config, version: str) -> dict:
    """Move the alias `champion` back to an earlier version and restore its bundle."""
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking.uri)
    client = mlflow.MlflowClient()
    target = client.get_model_version(cfg.project, version)
    client.set_registered_model_alias(cfg.project, "champion", target.version)
    out_dir = Path(cfg.paths.models) / "champion"
    out_dir.mkdir(parents=True, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(
        run_id=target.run_id, artifact_path="bundle/model_bundle.joblib")
    shutil.copy(local, out_dir / "model_bundle.joblib")
    return {"promoted": True, "rolled_back_to": target.version,
            "bundle": str(out_dir / "model_bundle.joblib")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Model registry")
    parser.add_argument("command", choices=["promote", "rollback"])
    parser.add_argument("--version", help="model version for rollback")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--force", action="store_true", help="promote even if the gate fails")
    args = parser.parse_args(argv)
    if args.command == "rollback":
        if not args.version:
            parser.error("rollback needs --version")
        result = rollback(load_config(args.config), args.version)
    else:
        result = promote(load_config(args.config), args.force)
    print(json.dumps(result, indent=2))
    return 0 if result.get("promoted") or "already" in result.get("reason", "") else 1


if __name__ == "__main__":
    sys.exit(main())
