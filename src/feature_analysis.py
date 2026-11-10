"""Weeks 8-9 evaluation: do the new metadata features help?

Compares three feature sets on the SAME repeated stratified folds:
  - behavioral: the midterm features (open rate, frequency, recency, count)
  - metadata:   the new Gmail-tab / Important / unsubscribe / sender-type features
  - combined:   both
for Logistic Regression and Random Forest, next to the majority and rule
baselines. Main metrics are balanced accuracy and interested-sender recall
(F1 on the 80% majority class can't tell a model from a constant guess).

Success check from the midterm plan: held-out permutation importance above zero
for at least one new feature. Importance is computed on each test fold, never on
training data, and reported as mean +/- std across folds.

Writes reports/week8/results.json and figures. Run from the repo root:
    python src/feature_analysis.py
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedStratifiedKFold

from midterm_analysis import (
    AQUA, BLUE, CLASS_COLORS, GRAY, GRID, ORANGE, SURFACE, TEXT_2, make_logreg,
    metrics, style_axes,
)
from rule_baseline import apply_rule, load_labeled_data
from train_models import FEATURE_COLUMNS, RANDOM_STATE, make_random_forest

OUT_DIR = "reports/week8"
N_SPLITS, N_REPEATS = 5, 10

METADATA_COLUMNS = [
    "share_promotions", "share_updates", "share_social", "share_primary",
    "share_important", "share_unsubscribe", "is_noreply", "is_freemail",
    "domain_sender_count",
]
FEATURE_SETS = {
    "behavioral": FEATURE_COLUMNS,
    "metadata": METADATA_COLUMNS,
    "combined": FEATURE_COLUMNS + METADATA_COLUMNS,
}
MODELS = {"Logistic Regression": make_logreg, "Random Forest": make_random_forest}
HEADLINE = ["balanced_accuracy", "recall_interested", "recall_uninterested", "f1_uninterested", "roc_auc"]


def save(fig, name):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


def summarize(folds):
    keys = folds[0].keys()
    return {k: {"mean": float(np.nanmean([f.get(k, np.nan) for f in folds])),
                "std": float(np.nanstd([f.get(k, np.nan) for f in folds]))} for k in keys}


def compare_feature_sets(df, cv):
    y = df["y_true"]
    results = {"Majority (always uninterested)": [], "Rule (open_rate == 0)": []}
    for set_name in FEATURE_SETS:
        for model_name in MODELS:
            results[f"{model_name} [{set_name}]"] = []
    perm = {m: [] for m in MODELS}

    combined = FEATURE_SETS["combined"]
    for train_idx, test_idx in cv.split(df, y):
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        results["Majority (always uninterested)"].append(metrics(y_te, np.ones(len(test_idx), dtype=int)))
        results["Rule (open_rate == 0)"].append(metrics(y_te, apply_rule(df.iloc[test_idx]).to_numpy()))
        for set_name, cols in FEATURE_SETS.items():
            X_tr, X_te = df.iloc[train_idx][cols], df.iloc[test_idx][cols]
            for model_name, make in MODELS.items():
                model = make().fit(X_tr, y_tr)
                results[f"{model_name} [{set_name}]"].append(
                    metrics(y_te, model.predict(X_te), model.predict_proba(X_te)[:, 1])
                )
                if set_name == "combined":
                    r = permutation_importance(model, X_te, y_te, scoring="balanced_accuracy",
                                               n_repeats=10, random_state=RANDOM_STATE)
                    perm[model_name].append(r.importances_mean)

    summary = {name: summarize(folds) for name, folds in results.items()}
    importance = {
        m: {f: {"mean": float(np.mean(np.array(v)[:, i])), "std": float(np.std(np.array(v)[:, i])),
                "share_folds_positive": float(np.mean(np.array(v)[:, i] > 0))}
            for i, f in enumerate(combined)}
        for m, v in perm.items()
    }
    return summary, importance


def class_means(df):
    cols = FEATURE_SETS["combined"]
    return {cls: {c: float(df.loc[df.label == cls, c].mean()) for c in cols}
            for cls in ("interested", "uninterested")}


def plot_ablation(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, metric, title in ((axes[0], "balanced_accuracy", "Balanced accuracy"),
                              (axes[1], "recall_interested", "Interested-sender recall")):
        groups = list(FEATURE_SETS)
        x = np.arange(len(groups))
        w = 0.36
        for k, (model_name, color) in enumerate((("Logistic Regression", ORANGE), ("Random Forest", AQUA))):
            vals = [summary[f"{model_name} [{g}]"][metric] for g in groups]
            ax.bar(x + (k - 0.5) * w, [v["mean"] for v in vals], w, yerr=[v["std"] for v in vals],
                   color=color, label=model_name, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
        for name, color, ls in (("Rule (open_rate == 0)", BLUE, "-"), ("Majority (always uninterested)", GRAY, "--")):
            ax.axhline(summary[name][metric]["mean"], color=color, ls=ls, lw=1.4, label=name)
        ax.set_xticks(x, groups)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = os.path.join(OUT_DIR, "fig_feature_set_ablation.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


def plot_importance(importance):
    cols = FEATURE_SETS["combined"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ypos = np.arange(len(cols))[::-1]
    h = 0.38
    for k, (model_name, color) in enumerate((("Logistic Regression", ORANGE), ("Random Forest", AQUA))):
        p = importance[model_name]
        ax.barh(ypos + (h / 2 if k == 0 else -h / 2), [p[c]["mean"] for c in cols],
                xerr=[p[c]["std"] for c in cols], height=h, color=color, label=model_name,
                error_kw={"ecolor": TEXT_2, "elinewidth": 0.8, "capsize": 2})
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.axhline(len(cols) - len(FEATURE_COLUMNS) - 0.5, color=GRID, lw=1, ls=":")
    ax.set_yticks(ypos, cols)
    ax.set_title("Held-out permutation importance, combined feature set\n"
                 "(drop in balanced accuracy when the feature is shuffled; mean ± std over folds)",
                 fontsize=10, loc="left")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style_axes(ax)
    save(fig, "fig_permutation_importance_combined.png")


def plot_new_feature_distributions(df):
    cols = ["share_updates", "share_promotions", "share_important", "share_unsubscribe",
            "is_noreply", "domain_sender_count"]
    fig, axes = plt.subplots(1, len(cols), figsize=(13, 2.8))
    for ax, c in zip(axes, cols):
        for i, cls in enumerate(("interested", "uninterested")):
            vals = df.loc[df.label == cls, c]
            jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=10, alpha=0.6, color=CLASS_COLORS[cls])
            ax.hlines(vals.mean(), i - 0.3, i + 0.3, color=TEXT_2, lw=1.5)
        ax.set_xticks([0, 1], ["int.", "unint."])
        ax.set_title(c, fontsize=9, loc="left")
        style_axes(ax)
    save(fig, "fig_new_feature_distributions.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["all", "user", "claude"], default="all",
                        help="Restrict to labels assigned by this labeler (label_source column)")
    args = parser.parse_args()
    if args.source != "all":
        OUT_DIR = os.path.join(OUT_DIR, f"{args.source}_labels_only")
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_labeled_data()
    if args.source != "all":
        sources = pd.read_csv("data/sender_labels.csv", keep_default_na=False)[["sender", "label_source"]]
        df = df.merge(sources, on="sender")
        df = df[df["label_source"] == args.source]
    print(f"Label source: {args.source}")
    df = df[df["label"].isin(["interested", "uninterested"])].reset_index(drop=True)
    missing = [c for c in FEATURE_SETS["combined"] if c not in df]
    if missing:
        sys.exit(f"sender_features.csv lacks {missing}; re-run aggregate_features.py on a new pull.")
    df[METADATA_COLUMNS] = df[METADATA_COLUMNS].fillna(0)

    y = df["y_true"]
    n_int, n_unint = int((y == 0).sum()), int((y == 1).sum())
    print(f"{len(df)} labeled senders ({n_unint} uninterested / {n_int} interested)")
    n_splits = min(N_SPLITS, n_int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=N_REPEATS, random_state=RANDOM_STATE)

    summary, importance = compare_feature_sets(df, cv)
    print(f"\n{'model':48s} " + " ".join(f"{m[:12]:>12s}" for m in HEADLINE))
    for name, s in summary.items():
        print(f"{name:48s} " + " ".join(
            f"{s[m]['mean']:6.3f}±{s[m]['std']:.2f}" if m in s else f"{'':>12s}" for m in HEADLINE))
    print("\nHeld-out permutation importance (combined set):")
    for m, imp in importance.items():
        print(f"  {m}")
        for f, v in sorted(imp.items(), key=lambda kv: -kv[1]["mean"]):
            print(f"    {f:22s} {v['mean']:+.4f} ± {v['std']:.4f}  (positive in {v['share_folds_positive']:.0%} of folds)")

    plot_ablation(summary)
    plot_importance(importance)
    plot_new_feature_distributions(df)

    results = {
        "label_source": args.source,
        "n_senders": len(df), "n_interested": n_int, "n_uninterested": n_unint,
        "cv": f"{n_splits}-fold stratified x {N_REPEATS} repeats",
        "feature_sets": FEATURE_SETS,
        "summary": summary,
        "permutation_importance_combined": importance,
        "class_means": class_means(df),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUT_DIR}/results.json")
