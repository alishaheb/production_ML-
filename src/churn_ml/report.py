"""Figures and the model card. All content comes from measured values."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

SERIES = ["#2a78d6", "#eb6834"]  # fixed order: champion, then the other candidate
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _save(fig, path: Path):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y, probs: dict[str, np.ndarray], path: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for color, (name, p) in zip(SERIES, probs.items(), strict=False):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        a.plot(fpr, tpr, color=color, linewidth=2, label=name)
        b.plot(rec, prec, color=color, linewidth=2, label=name)
    a.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="chance")
    b.axhline(y.mean(), color=MUTED, linewidth=1, linestyle=":", label="prevalence")
    _style(a, "ROC curve (test set)", "False positive rate", "True positive rate")
    _style(b, "Precision-recall curve (test set)", "Recall", "Precision")
    for ax in (a, b):
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _save(fig, path)


def plot_calibration(y, probs: dict[str, np.ndarray], path: Path, n_bins: int = 10):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="perfect")
    for color, (name, p) in zip(SERIES, probs.items(), strict=False):
        chunks = np.array_split(np.argsort(p, kind="stable"), n_bins)
        ax.plot([p[c].mean() for c in chunks], [y[c].mean() for c in chunks],
                color=color, linewidth=2, marker="o", markersize=5, label=name)
    _style(ax, "Calibration (test set, 10 equal-mass bins)",
           "Mean predicted probability", "Observed positive rate")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _save(fig, path)


def plot_shap_importance(importance: pd.Series, path: Path, model_name: str):
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color=SERIES[0], height=0.6)
    _style(ax, f"Global importance: mean |SHAP| per feature ({model_name}, test set)",
           "Mean absolute SHAP value (log-odds)", "")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_shap_beeswarm(values, Z, names, path: Path):
    import shap

    plt.figure()
    shap.summary_plot(values, Z, feature_names=names, max_display=15, show=False)
    plt.title("SHAP values per encoded column (log-odds), top 15", loc="left", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close("all")


def plot_profit(decision: dict, path: Path):
    curve = decision["curve"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(curve["threshold"], curve["profit_per_1000"], color=SERIES[0], linewidth=2)
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    for name, s_ in decision["strategies"].items():
        if name != "offer_to_all":
            ax.plot([s_["threshold"]], [s_["value"]], marker="o", markersize=8,
                    color=SERIES[0], markeredgecolor=SURFACE, markeredgewidth=2)
            ax.annotate(name.replace("_", " "), (s_["threshold"], s_["value"]),
                        textcoords="offset points", xytext=(8, 6), fontsize=8, color=INK)
    _style(ax, "Profit per 1,000 customers (test set, ASSUMED business values)",
           "Decision threshold", "Profit")
    _save(fig, path)


def _fmt(m: dict) -> str:
    return f"{m['value']:.3f} ({m['ci_low']:.3f} to {m['ci_high']:.3f})"


def write_model_card(results: dict, path: Path):
    r = results
    champ = r["champion"]["name"]
    ci = int(r["evaluation"]["ci"] * 100)
    rows = ["| Model | ROC AUC | PR AUC | Log loss | Brier | ECE |", "|---|---|---|---|---|---|"]
    for name, m in r["test"]["models"].items():
        tag = " (champion)" if name == champ else ""
        rows.append(
            f"| {name}{tag} | {_fmt(m['roc_auc'])} | {_fmt(m['pr_auc'])} | "
            f"{_fmt(m['log_loss'])} | {_fmt(m['brier'])} | {_fmt(m['ece'])} |"
        )
    b = r["test"]["prevalence_baseline"]
    rows.append(f"| prevalence baseline | 0.500 | {b['pr_auc']:.3f} | {b['log_loss']:.3f} | "
                f"{b['brier']:.3f} | - |")
    cm = r["test"]["confusion_at_threshold"]
    cmet = r["test"]["models"][champ]
    lines = [
        f"# Model card: {r['project']}",
        "",
        f"- Model version: `{r['metadata']['model_version']}`",
        f"- Trained (UTC): {r['metadata']['trained_at']}",
        f"- Champion: **{champ}**. Reason: {r['champion']['reason']}.",
        f"- Parameters: `{r['candidates'][champ]['best_params']}`",
        f"- Data: {r['data']['n_rows']} rows, positive rate {r['data']['positive_rate']:.3f}, "
        f"sha256 `{r['data']['sha256']}`",
        f"- Split: train {r['data']['n_train']} / validation {r['data']['n_val']} / "
        f"test {r['data']['n_test']} (stratified, seed {r['seed']})",
        "",
        "## Selection (cross-validation on the training part only)",
        "",
        "| Model | CV log loss (mean, SE) | CV ROC AUC |",
        "|---|---|---|",
    ]
    for name, c in r["candidates"].items():
        lines.append(f"| {name} | {c['cv_log_loss_mean']:.4f} (SE {c['cv_log_loss_se']:.4f}) | "
                     f"{c['cv_roc_auc_mean']:.4f} |")
    lines += [
        "",
        f"## Test results (used one time; value and {ci}% bootstrap interval, "
        f"{r['evaluation']['n_bootstrap']} resamples)",
        "",
        *rows,
        "",
    ]
    for pair, d in r["test"].get("paired_difference", {}).items():
        lines.append(
            f"Paired difference {pair}: ROC AUC {_fmt(d['roc_auc'])}, "
            f"log loss {_fmt(d['log_loss'])}. An interval that includes 0 means that the test "
            "set cannot separate the two models."
        )
        lines.append("")
    lines += [
        f"## Decision threshold: {r['threshold']['value']:.4f} "
        f"(policy `{r['threshold']['policy']}`, selected on validation data)",
        "",
        f"- Precision {_fmt(cmet['precision'])}, recall {_fmt(cmet['recall'])}, "
        f"F1 {_fmt(cmet['f1'])}",
        f"- Confusion matrix (test): TP {cm['tp']}, FP {cm['fp']}, FN {cm['fn']}, TN {cm['tn']}",
        "",
    ]
    if r["test"].get("slices"):
        lines += ["## Slices (test set)", "", "| Slice | n | Positive rate | ROC AUC | Recall |",
                  "|---|---|---|---|---|"]
        for s in r["test"]["slices"]:
            lines.append(f"| {s['feature']}={s['value']} | {s['n']} | {s['positive_rate']:.3f} | "
                         f"{_fmt(s['roc_auc'])} | {_fmt(s['recall'])} |")
        lines += ["", "Small slices have wide intervals. Do not conclude that a difference is "
                  "real unless the intervals are clearly apart.", ""]
    cf = r["test"]["conformal"]
    lines += [
        f"## Conformal prediction sets (target coverage {1 - cf['alpha']:.0%})",
        "",
        f"- Measured coverage on test: {cf['coverage']:.3f} "
        f"({cf['coverage_ci_low']:.3f} to {cf['coverage_ci_high']:.3f}). "
        f"Class 0: {cf['coverage_class_0']:.3f}. Class 1: {cf['coverage_class_1']:.3f}.",
        f"- One class: {cf['fraction_single_class']:.1%} of rows. Both classes (model is not "
        f"sure): {cf['fraction_both_classes']:.1%}. Empty: {cf['fraction_empty']:.1%}.",
        "- The guarantee is for the average of all rows. It is not a guarantee for one class "
        "or one customer.",
        "",
    ]
    d = r["test"]["decision"]
    a = d["assumptions"]
    lines += [
        "## Profit (ASSUMED business values, not measured)",
        "",
        f"Assumptions: a kept customer is worth {a['value_retained']:g}, an offer costs "
        f"{a['offer_cost']:g}, and the offer keeps {a['offer_success_rate']:.0%} of real "
        f"churners. Break-even probability: {d['break_even_probability']:.3f}.",
        "",
        "| Strategy | Threshold | Customers targeted | Profit per 1,000 customers |",
        "|---|---|---|---|",
    ]
    for name, s_ in d["strategies"].items():
        lines.append(f"| {name.replace('_', ' ')} | {s_['threshold']:.3f} | "
                     f"{s_['fraction_targeted']:.1%} | {s_['value']:,.0f} "
                     f"({s_['ci_low']:,.0f} to {s_['ci_high']:,.0f}) |")
    lines += ["", "The success rate is a causal quantity. Only an experiment can measure it "
              "(see `uplift.py`).", ""]
    e = r["explainability"]
    lines += [
        "## Explainability (SHAP)",
        "",
        f"- Explainer: {e['explainer']}. Units: log-odds.",
        f"- Local accuracy check: max |logit(p) - (base + sum of SHAP)| = "
        f"{e['max_additivity_error']:.2e} on {e['n_rows']} test rows.",
        f"- Agreement with permutation importance (Spearman rank correlation): "
        f"{e['spearman_vs_permutation']:.2f}.",
        "",
        "| Rank | Feature | Mean abs SHAP | Permutation importance (log loss increase) |",
        "|---|---|---|---|",
    ]
    for i, row in enumerate(e["importance"][:10], 1):
        lines.append(f"| {i} | {row['feature']} | {row['mean_abs_shap']:.4f} | "
                     f"{row['permutation_importance']:.4f} |")
    lines += ["", "Grouped importance (related features as one group):", "",
              "| Rank | Feature or group | Mean abs SHAP |", "|---|---|---|"]
    for i, row in enumerate(e["grouped_importance"][:6], 1):
        lines.append(f"| {i} | {row['feature']} | {row['mean_abs_shap']:.4f} |")
    it = e.get("interactions")
    if it:
        share = it["total_interaction"] / (it["total_interaction"] + it["total_main_effect"])
        lines += ["", f"Interactions ({it['n_rows']} rows): {share:.1%} of the total mean "
                  "absolute attribution is interaction between features.", "",
                  "| Pair | Mean abs interaction |", "|---|---|"]
        for row in it["top_pairs"][:5]:
            lines.append(f"| {row['features'][0]} x {row['features'][1]} | "
                         f"{row['mean_abs_interaction']:.4f} |")
    else:
        lines += ["", "Interactions: none. A linear model has no interactions by design."]
    lines += [
        "",
        "## Limits",
        "",
        "- SHAP values describe how the model uses its inputs. They are not causal effects.",
        "- Correlated features share credit. The split between them is not reliable.",
        "- The intervals show test-set sampling error only (one split, one training run).",
        "- The data is a public sample. Performance on your population can be different.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
