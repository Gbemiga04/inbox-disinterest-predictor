"""Deeper evaluation for the midterm, responding to instructor feedback:

1. Baselines + class-aware metrics: adds an always-"uninterested" majority
   baseline and balanced accuracy / interested-class recall, since F1 on the
   80% majority class can't tell a real model from a constant guess.
2. Confusion matrices (out-of-fold) for the rule and both models.
3. Feature distributions by class -- can the features separate the classes?
4. Learning curve -- tests the Report 1 claim that sample size is the problem.
5. Feature contributions -- held-out permutation importance vs. Random
   Forest impurity importance vs. Logistic Regression coefficients.
6. Error analysis -- interested senders flagged as uninterested, with the
   Gmail category labels those senders carry.
7. Temporal generalization -- train on the Sep 9-14 snapshot, test on the
   same labeled senders' *later* emails (Oct 1-6 snapshot).

Writes figures to reports/midterm/ and all numbers to
reports/midterm/results.json. Run from the repo root:
    python src/midterm_analysis.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aggregate_features import aggregate
from rule_baseline import apply_rule, load_labeled_data
from train_models import FEATURE_COLUMNS, RANDOM_STATE, make_cv, make_random_forest

OUT_DIR = "reports/midterm"
LATER_SNAPSHOT = "data/later_messages_2026-10-06.csv"

# dataviz reference palette: categorical slots 1-3 (validated all-pairs) +
# neutral gray for the do-nothing baseline.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e1e0d9"
GRAY = "#898781"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CLASS_COLORS = {"interested": BLUE, "uninterested": ORANGE}
MODEL_COLORS = {
    "Majority (always uninterested)": GRAY,
    "Rule (open_rate == 0)": BLUE,
    "Logistic Regression": ORANGE,
    "Random Forest": AQUA,
}


def make_logreg():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE),
    )


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.label.set_color(TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def save(fig, name):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


def metrics(y_true, y_pred, y_score=None):
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_uninterested": f1_score(y_true, y_pred, zero_division=0),
        "recall_uninterested": recall_score(y_true, y_pred, zero_division=0),
        # share of senders I care about that are correctly left unflagged
        "recall_interested": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
    }
    if y_score is not None and len(set(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
    return out


# ---------------------------------------------------------------- 1 + 2
def cross_validated_comparison(df):
    X, y = df[FEATURE_COLUMNS], df["y_true"]
    fold_scores = {name: [] for name in MODEL_COLORS}
    oof = {name: np.zeros(len(df), dtype=int) for name in MODEL_COLORS}

    for train_idx, test_idx in make_cv().split(X, y):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        preds = {
            "Majority (always uninterested)": (np.ones(len(test_idx), dtype=int), None),
            "Rule (open_rate == 0)": (apply_rule(df.iloc[test_idx]).to_numpy(), None),
        }
        for name, model in (("Logistic Regression", make_logreg()), ("Random Forest", make_random_forest())):
            model.fit(X_tr, y_tr)
            preds[name] = (model.predict(X_te), model.predict_proba(X_te)[:, 1])
        for name, (pred, score) in preds.items():
            fold_scores[name].append(metrics(y_te, pred, score))
            oof[name][test_idx] = pred

    summary = {}
    for name, folds in fold_scores.items():
        keys = folds[0].keys()
        summary[name] = {
            k: {"mean": float(np.mean([f[k] for f in folds])), "std": float(np.std([f[k] for f in folds]))}
            for k in keys
        }
        summary[name]["confusion_matrix"] = confusion_matrix(y, oof[name], labels=[0, 1]).tolist()
    return summary, oof


def plot_metric_comparison(summary):
    metric_keys = [
        ("f1_uninterested", "F1 (uninterested)"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("recall_interested", "Interested senders kept"),
    ]
    names = list(MODEL_COLORS)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, metric_keys):
        means = [summary[n][key]["mean"] for n in names]
        stds = [summary[n][key]["std"] for n in names]
        ypos = np.arange(len(names))[::-1]
        ax.barh(ypos, means, xerr=stds, color=[MODEL_COLORS[n] for n in names],
                height=0.62, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 3})
        for yp, m, sd in zip(ypos, means, stds):
            inside = m > 0.25
            ax.text(0.02 if inside else m + sd + 0.03, yp, f"{m:.2f}", va="center", ha="left",
                    fontsize=8.5, color="white" if inside else TEXT, fontweight="bold")
        ax.set_xlim(0, 1.05)
        ax.set_yticks(np.arange(len(names))[::-1], names)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.axvline(0.5, color=GRID, lw=1, ls="--", zorder=0)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        style_axes(ax)
    fig.suptitle("5-fold stratified CV, mean ± std across folds (n = 92 senders)",
                 fontsize=9, color=TEXT_2, x=0.01, ha="left")
    save(fig, "fig_metric_comparison.png")


def plot_confusion_matrices(summary):
    names = ["Rule (open_rate == 0)", "Logistic Regression", "Random Forest"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, name in zip(axes, names):
        cm = np.array(summary[name]["confusion_matrix"])
        ax.imshow(np.zeros_like(cm), cmap="Greys", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            correct = i == j
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                       color="#e1f4e1" if correct else "#fbe4e3"))
            ax.text(j, i, str(v), ha="center", va="center", fontsize=15, fontweight="bold", color=TEXT)
        ax.set_xticks([0, 1], ["interested", "uninterested"])
        ax.set_yticks([0, 1], ["interested", "uninterested"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("My label")
        ax.set_title(name, fontsize=10.5)
        style_axes(ax)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Out-of-fold confusion matrices (green = correct, red = error)",
                 fontsize=9, color=TEXT_2, x=0.01, ha="left")
    save(fig, "fig_confusion_matrices.png")


# ---------------------------------------------------------------- 3
def plot_feature_distributions(df):
    rng = np.random.default_rng(RANDOM_STATE)
    titles = {
        "open_rate": "Open rate",
        "sending_frequency": "Sending frequency (msgs/day)",
        "recency_days": "Recency (days since last msg)",
        "message_count": "Message count (log scale)",
    }
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
    for ax, feat in zip(axes, FEATURE_COLUMNS):
        for i, cls in enumerate(["interested", "uninterested"]):
            vals = df.loc[df["label"] == cls, feat].to_numpy()
            x = i + rng.uniform(-0.18, 0.18, len(vals))
            ax.scatter(x, vals, s=22, color=CLASS_COLORS[cls], alpha=0.75,
                       edgecolors=SURFACE, linewidths=0.8)
            med = np.median(vals)
            ax.plot([i - 0.3, i + 0.3], [med, med], color=TEXT, lw=2)
        ax.set_xticks([0, 1], [f"interested\n(n={(df.label == 'interested').sum()})",
                               f"uninterested\n(n={(df.label == 'uninterested').sum()})"])
        ax.set_xlim(-0.6, 1.6)
        if feat == "message_count":
            ax.set_yscale("log")
        ax.set_title(titles[feat], fontsize=10, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        style_axes(ax)
    fig.suptitle("Feature values by my label (black bar = median)",
                 fontsize=9, color=TEXT_2, x=0.01, ha="left")
    save(fig, "fig_feature_distributions.png")
    return {
        cls: {f: float(df.loc[df.label == cls, f].median()) for f in FEATURE_COLUMNS}
        for cls in ["interested", "uninterested"]
    }


# ---------------------------------------------------------------- 4
def learning_curves(df):
    X, y = df[FEATURE_COLUMNS], df["y_true"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    sizes = np.linspace(0.3, 1.0, 6)
    results = {}
    for name, model in (("Logistic Regression", make_logreg()), ("Random Forest", make_random_forest())):
        n, _, test = learning_curve(
            model, X, y, cv=cv, train_sizes=sizes, scoring="balanced_accuracy",
            shuffle=True, random_state=RANDOM_STATE, error_score=np.nan,
        )
        results[name] = {
            "train_size": n.tolist(),
            "mean": np.nanmean(test, axis=1).tolist(),
            "std": np.nanstd(test, axis=1).tolist(),
        }

    rule_bal = balanced_accuracy_score(y, apply_rule(df))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name, r in results.items():
        m, s = np.array(r["mean"]), np.array(r["std"])
        ax.plot(r["train_size"], m, color=MODEL_COLORS[name], lw=2, marker="o", ms=5, label=name)
        ax.fill_between(r["train_size"], m - s, m + s, color=MODEL_COLORS[name], alpha=0.12, lw=0)
    ax.axhline(rule_bal, color=BLUE, lw=2, ls="--", label=f"Rule (open_rate == 0) = {rule_bal:.2f}")
    ax.axhline(0.5, color=GRAY, lw=1.2, ls=":", label="Chance / majority = 0.50")
    ax.set_xlabel("Training senders")
    ax.set_ylabel("Held-out balanced accuracy")
    ax.set_ylim(0.2, 0.85)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Learning curve (5-fold CV × 10 repeats; band = ±1 std)", fontsize=10, loc="left")
    style_axes(ax)
    save(fig, "fig_learning_curve.png")
    results["rule_balanced_accuracy"] = rule_bal
    return results


# ---------------------------------------------------------------- 5
def feature_contributions(df):
    X, y = df[FEATURE_COLUMNS], df["y_true"]
    perm = {name: [] for name in ("Logistic Regression", "Random Forest")}
    for train_idx, test_idx in make_cv().split(X, y):
        for name, model in (("Logistic Regression", make_logreg()), ("Random Forest", make_random_forest())):
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            r = permutation_importance(
                model, X.iloc[test_idx], y.iloc[test_idx], scoring="balanced_accuracy",
                n_repeats=30, random_state=RANDOM_STATE,
            )
            perm[name].append(r.importances_mean)

    rf = make_random_forest().fit(X, y)
    lr = make_logreg().fit(X, y)
    out = {
        "rf_impurity_importance": dict(zip(FEATURE_COLUMNS, rf.feature_importances_.tolist())),
        "lr_standardized_coef": dict(zip(FEATURE_COLUMNS, lr[-1].coef_[0].tolist())),
    }
    for name, vals in perm.items():
        arr = np.array(vals)
        out[f"permutation_{name}"] = {
            f: {"mean": float(arr[:, i].mean()), "std": float(arr[:, i].std())}
            for i, f in enumerate(FEATURE_COLUMNS)
        }

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ypos = np.arange(len(FEATURE_COLUMNS))[::-1]
    ax = axes[0]
    ax.barh(ypos, [out["rf_impurity_importance"][f] for f in FEATURE_COLUMNS], color=AQUA, height=0.6)
    ax.set_yticks(ypos, FEATURE_COLUMNS)
    ax.set_title("Random Forest impurity importance\n(computed on training data)", fontsize=10, loc="left")
    ax.set_xlabel("Share of total impurity decrease")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    style_axes(ax)

    ax = axes[1]
    h = 0.36
    for k, (name, color) in enumerate((("Logistic Regression", ORANGE), ("Random Forest", AQUA))):
        p = out[f"permutation_{name}"]
        ax.barh(ypos + (h / 2 if k == 0 else -h / 2), [p[f]["mean"] for f in FEATURE_COLUMNS],
                xerr=[p[f]["std"] for f in FEATURE_COLUMNS], height=h, color=color, label=name,
                error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.set_yticks(ypos, FEATURE_COLUMNS)
    ax.set_title("Permutation importance on held-out folds\n(drop in balanced accuracy when shuffled)",
                 fontsize=10, loc="left")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    style_axes(ax)
    save(fig, "fig_feature_importance.png")
    return out


# ---------------------------------------------------------------- 6
def sender_categories(raw):
    """Share of each sender's messages carrying each Gmail system label."""
    raw = raw.copy()
    lab = raw["labels"].fillna("")
    for tag in ("CATEGORY_PROMOTIONS", "CATEGORY_UPDATES", "CATEGORY_SOCIAL", "IMPORTANT"):
        raw[tag] = lab.str.contains(tag)
    return raw.groupby("sender")[["CATEGORY_PROMOTIONS", "CATEGORY_UPDATES", "CATEGORY_SOCIAL", "IMPORTANT"]].mean()


def error_analysis(df, oof, later_raw):
    cats = sender_categories(later_raw)
    interested = df[df["y_true"] == 0].copy()
    idx = interested.index
    interested["rule_flags"] = oof["Rule (open_rate == 0)"][idx] == 1
    interested["rf_flags"] = oof["Random Forest"][idx] == 1
    interested["lr_flags"] = oof["Logistic Regression"][idx] == 1

    def main_category(sender):
        if sender not in cats.index:
            return "not in later pull"
        row = cats.loc[sender]
        parts = []
        for tag, short in (("CATEGORY_PROMOTIONS", "Promotions"), ("CATEGORY_UPDATES", "Updates"),
                           ("CATEGORY_SOCIAL", "Social")):
            if row[tag] >= 0.5:
                parts.append(short)
        if row["IMPORTANT"] >= 0.5:
            parts.append("Important")
        return ", ".join(parts) or "Primary"

    interested["gmail_category"] = interested["sender"].map(main_category)
    rows = interested.sort_values(["rf_flags", "message_count"], ascending=False)[
        ["sender", "message_count", "open_rate", "gmail_category", "rule_flags", "lr_flags", "rf_flags"]
    ]

    # Category vs. label on every labeled sender that appears in the later pull
    merged = df.merge(cats, left_on="sender", right_index=True)
    by_label = merged.groupby("label")[["CATEGORY_PROMOTIONS", "CATEGORY_UPDATES", "IMPORTANT"]].mean()
    counts = merged["label"].value_counts().to_dict()
    return {
        "interested_rows": rows.to_dict("records"),
        "n_interested": int(len(interested)),
        "rule_false_flags": int(interested["rule_flags"].sum()),
        "lr_false_flags": int(interested["lr_flags"].sum()),
        "rf_false_flags": int(interested["rf_flags"].sum()),
        "category_share_by_label": by_label.round(3).to_dict("index"),
        "category_n_by_label": {k: int(v) for k, v in counts.items()},
    }


# ---------------------------------------------------------------- 7
def temporal_test(df, later_raw):
    pulled_at = pd.to_datetime(later_raw["timestamp"], utc=True).max()
    later = aggregate(later_raw.copy(), now=pulled_at.to_pydatetime())
    later = later.merge(df[["sender", "label", "y_true"]], on="sender")
    X_tr, y_tr = df[FEATURE_COLUMNS], df["y_true"]
    X_te, y_te = later[FEATURE_COLUMNS], later["y_true"]

    results = {
        "window_train": "2026-09-09 to 2026-09-14 (300 messages)",
        "window_test": (f"{pd.to_datetime(later_raw['timestamp']).min():%Y-%m-%d} to "
                        f"{pulled_at:%Y-%m-%d} ({len(later_raw)} messages)"),
        "n_test_senders": int(len(later)),
        "n_test_interested": int((y_te == 0).sum()),
        "n_new_unlabeled_senders": int(later_raw["sender"].nunique() - len(later)),
        "models": {},
    }
    results["models"]["Majority (always uninterested)"] = metrics(y_te, np.ones(len(y_te), dtype=int))
    results["models"]["Rule (open_rate == 0)"] = metrics(y_te, apply_rule(later))
    for name, model in (("Logistic Regression", make_logreg()), ("Random Forest", make_random_forest())):
        model.fit(X_tr, y_tr)
        results["models"][name] = metrics(y_te, model.predict(X_te), model.predict_proba(X_te)[:, 1])
    # how stable is the rule's input for the same sender across the two windows?
    both = later.merge(df[["sender", "open_rate"]], on="sender", suffixes=("_later", "_train"))
    results["rule_decision_changed"] = int(
        ((both["open_rate_later"] == 0) != (both["open_rate_train"] == 0)).sum()
    )
    return results


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_labeled_data().reset_index(drop=True)
    later_raw = pd.read_csv(LATER_SNAPSHOT)
    y = df["y_true"]
    print(f"{len(df)} labeled senders ({int(y.sum())} uninterested / {int((1 - y).sum())} interested)")

    results = {"n": int(len(df)), "n_uninterested": int(y.sum()), "n_interested": int((1 - y).sum())}
    results["interested_never_opened"] = int(((df.label == "interested") & (df.open_rate == 0)).sum())
    results["uninterested_never_opened"] = int(((df.label == "uninterested") & (df.open_rate == 0)).sum())
    results["later_unread_share"] = float(later_raw["is_unread"].mean())

    print("1-2. CV comparison + confusion matrices")
    summary, oof = cross_validated_comparison(df)
    results["cv"] = summary
    plot_metric_comparison(summary)
    plot_confusion_matrices(summary)

    print("3. Feature distributions")
    results["medians_by_label"] = plot_feature_distributions(df)

    print("4. Learning curve")
    results["learning_curve"] = learning_curves(df)

    print("5. Feature contributions")
    results["feature_contributions"] = feature_contributions(df)

    print("6. Error analysis")
    results["errors"] = error_analysis(df, oof, later_raw)

    print("7. Temporal test")
    results["temporal"] = temporal_test(df, later_raw)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Saved {OUT_DIR}/results.json")


if __name__ == "__main__":
    main()
