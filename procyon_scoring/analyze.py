#!/usr/bin/env python3
"""Analyze ProCyon QA scores and make vector and 300-dpi benchmark figures."""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve)


def metrics(y, score):
    pred = (score >= .5).astype(int)
    result = {"n": len(y), "n_positive": int(y.sum()), "n_negative": int((1-y).sum()),
              "prevalence": float(y.mean()), "threshold": .5,
              "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
              "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
              "specificity": recall_score(y, pred, pos_label=0, zero_division=0),
              "f1": f1_score(y, pred, zero_division=0), "mcc": matthews_corrcoef(y, pred)}
    result["auroc"] = roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan
    result["average_precision"] = average_precision_score(y, score) if len(np.unique(y)) == 2 else np.nan
    return result


def bootstrap(y, score, reps, seed):
    rng = np.random.default_rng(seed)
    values = {k: [] for k in ("auroc", "average_precision", "accuracy", "precision", "recall", "f1", "mcc")}
    # Stratification keeps both classes represented; these are pair-level CIs,
    # not independent-protein CIs.
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(pos) or not len(neg):
        return {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(reps):
            idx = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
            m = metrics(y[idx], score[idx])
            for k in values:
                values[k].append(m[k])
    return {k + "_ci_" + suffix: float(v) for k, vals in values.items()
            for suffix, v in zip(("lower", "upper"), np.percentile(vals, [2.5, 97.5]))}


def save(fig, path):
    fig.savefig(str(path) + ".pdf", bbox_inches="tight")
    fig.savefig(str(path) + ".svg", bbox_inches="tight")
    fig.savefig(str(path) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261207)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.predictions, dtype={"pair_id": str, "protein_id": str})
    if df.pair_id.duplicated().any():
        raise ValueError("Predictions contain duplicate pair IDs")
    df["label"] = pd.to_numeric(df.label, errors="raise")
    if not set(df.label.unique()).issubset({0, 1}):
        raise ValueError("Labels must be 0/1")
    coverage = df.groupby(["pair_type", "label", "status"], dropna=False).size().rename("n").reset_index()
    coverage.to_csv(a.out_dir / "coverage.csv", index=False)
    scored = df[df.status == "scored"].copy()
    scored["score_yes_vs_no"] = pd.to_numeric(scored.score_yes_vs_no, errors="raise")
    if scored.empty or not np.isfinite(scored.score_yes_vs_no).all() or not scored.score_yes_vs_no.between(0, 1).all():
        raise ValueError("No valid scored pairs, or score outside [0,1]")
    scored["prediction_0_5"] = (scored.score_yes_vs_no >= .5).astype(int)
    scored.to_csv(a.out_dir / "scored_pairs_with_calls.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    rows = []
    for kind, sub in scored.groupby("pair_type", sort=True):
        y = sub.label.to_numpy(dtype=int)
        score = sub.score_yes_vs_no.to_numpy(dtype=float)
        m = {"pair_type": kind, **metrics(y, score), **bootstrap(y, score, a.bootstrap, a.seed)}
        rows.append(m)
        c = confusion_matrix(y, (score >= .5).astype(int), labels=[0, 1])
        pd.DataFrame(c, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(a.out_dir / f"{kind}_confusion.csv")
        fig, ax = plt.subplots(figsize=(3.5, 3.4), constrained_layout=True)
        im = ax.imshow(c, cmap="Blues")
        for (i, j), v in np.ndenumerate(c):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > c.max()/2 else "black")
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["0", "1"], yticklabels=["0", "1"],
               xlabel="Predicted label (threshold 0.5)", ylabel="RoboKOP label", title=kind.replace("_", " "))
        fig.colorbar(im, ax=ax, fraction=.046)
        save(fig, a.out_dir / f"{kind}_confusion")
        if len(np.unique(y)) == 2:
            fpr, tpr, _ = roc_curve(y, score)
            precision, recall, _ = precision_recall_curve(y, score)
            fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.4), constrained_layout=True)
            axes[0].plot(fpr, tpr, color="#0072B2", label=f"AUROC = {m['auroc']:.3f}")
            axes[0].plot([0,1],[0,1], color="0.6", linestyle="--", linewidth=1)
            axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
            axes[0].legend(frameon=False, loc="lower right")
            axes[1].plot(recall, precision, color="#D55E00", label=f"Average precision = {m['average_precision']:.3f}")
            axes[1].axhline(y.mean(), color="0.6", linestyle="--", linewidth=1, label=f"Prevalence = {y.mean():.3f}")
            axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
            axes[1].legend(frameon=False, loc="lower left", fontsize=8)
            fig.suptitle(kind.replace("_", " "))
            save(fig, a.out_dir / f"{kind}_roc_pr")
    if not rows:
        raise ValueError("No scored pair types")
    pd.DataFrame(rows).to_csv(a.out_dir / "metrics.csv", index=False)
    (a.out_dir / "analysis_manifest.json").write_text(json.dumps({"threshold": .5, "bootstrap_replicates": a.bootstrap,
        "bootstrap": "stratified pair-level percentile intervals; not protein-clustered", "seed": a.seed,
        "note": "Negatives are unobserved graph pairs; scores are conditional yes/(yes+no), not calibrated probabilities."}, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
