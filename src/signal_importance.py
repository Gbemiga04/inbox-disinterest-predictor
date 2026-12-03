"""RQ2: which signals matter? Grouped importance for the final candidate model
(Logistic Regression on behavioral + Gmail metadata + body-snippet text).

Features are judged in three groups rather than one by one, because
individual features within a group are correlated (e.g. the Gmail tab shares
sum to ~1, and the 10 text components only mean something together):
  behavioral  open_rate, sending_frequency, recency_days
  metadata    Gmail tab shares, IMPORTANT share, List-Unsubscribe share,
              no-reply / freemail flags, domain sender count
  snippet     MiniLM embeddings of Gmail body snippets (PCA'd in-fold)

Two complementary measures, both on held-out folds (5-fold x N_REPEATS):
  1. Permutation: fit on the training fold, then shuffle one group's columns
     together across the test senders (N_PERM times) and measure how much
     balanced accuracy / ROC AUC drop. = how much the fitted model RELIES on it.
  2. Drop-group: retrain without the group and compare. = what the group adds
     that the others can't make up for (correlated groups can cover for each
     other here, so a small drop doesn't mean the signal is useless).

Writes reports/final/signal_importance.json + fig_signal_importance.png.
    python src/signal_importance.py
"""

import json
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from midterm_analysis import AQUA, BLUE, GRID, ORANGE, SURFACE, TEXT_2, style_axes
from model_config import METADATA_COLUMNS
from snippet_analysis import load_data, make_model
from snippet_features import SNIP_COLUMNS
from train_models import FEATURE_COLUMNS, RANDOM_STATE
from week10_analysis import N_REPEATS, splits, to_jsonable

OUT_DIR = "reports/final"
N_PERM = 20
GROUPS = {"behavioral": FEATURE_COLUMNS, "metadata": METADATA_COLUMNS, "snippet": SNIP_COLUMNS}
ALL_COLS = FEATURE_COLUMNS + METADATA_COLUMNS + SNIP_COLUMNS
COLORS = {"behavioral": BLUE, "metadata": AQUA, "snippet": ORANGE}


def scores(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    return balanced_accuracy_score(y, proba > 0.5), roc_auc_score(y, proba)


def run(df):
    y = df["y_true"]
    rng = np.random.default_rng(RANDOM_STATE)
    perm = {g: {"bal_acc": [], "auc": []} for g in GROUPS}
    drop = {g: {"bal_acc": [], "auc": []} for g in GROUPS}
    base = {"bal_acc": [], "auc": []}
    for r in range(N_REPEATS):
        for tr, te in splits(y, r):
            Xtr, Xte, ytr, yte = df.iloc[tr][ALL_COLS], df.iloc[te][ALL_COLS], y.iloc[tr], y.iloc[te]
            full = make_model("lr", ALL_COLS).fit(Xtr, ytr)
            b_ba, b_auc = scores(full, Xte, yte)
            base["bal_acc"].append(b_ba)
            base["auc"].append(b_auc)
            for g, cols in GROUPS.items():
                ba_d, auc_d = [], []
                for _ in range(N_PERM):
                    Xp = Xte.copy()
                    Xp[cols] = Xte[cols].to_numpy()[rng.permutation(len(Xte))]  # rows shuffled, group kept intact
                    ba, auc = scores(full, Xp, yte)
                    ba_d.append(b_ba - ba)
                    auc_d.append(b_auc - auc)
                perm[g]["bal_acc"].append(np.mean(ba_d))
                perm[g]["auc"].append(np.mean(auc_d))

                rest = [c for c in ALL_COLS if c not in cols]
                ba, auc = scores(make_model("lr", rest).fit(df.iloc[tr][rest], ytr), df.iloc[te][rest], yte)
                drop[g]["bal_acc"].append(b_ba - ba)
                drop[g]["auc"].append(b_auc - auc)

    def ms(v):
        return {"mean": float(np.mean(v)), "std": float(np.std(v)),
                "share_folds_positive": float(np.mean(np.array(v) > 0))}

    return {
        "baseline": {k: ms(v) for k, v in base.items()},
        "permutation_drop": {g: {k: ms(v) for k, v in d.items()} for g, d in perm.items()},
        "drop_group_retrain": {g: {k: ms(v) for k, v in d.items()} for g, d in drop.items()},
    }


def plot(res, n, n_user):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    groups = list(GROUPS)
    y = np.arange(len(groups))
    for ax, key, title in ((axes[0], "permutation_drop", "Shuffle the group on held-out senders"),
                           (axes[1], "drop_group_retrain", "Retrain without the group")):
        vals = [res[key][g]["auc"] for g in groups]
        ax.barh(y, [v["mean"] for v in vals], xerr=[v["std"] for v in vals], color=[COLORS[g] for g in groups],
                height=0.55, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
        for i, v in enumerate(vals):
            ax.text(max(v["mean"] + v["std"], 0) + 0.004, i, f"{v['mean']:+.3f}", va="center", fontsize=8, color=TEXT_2)
        ax.axvline(0, color=TEXT_2, lw=0.8)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("Drop in ROC AUC (higher = matters more)")
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        style_axes(ax)
    axes[0].set_yticks(y, groups)
    axes[0].invert_yaxis()
    fig.suptitle(f"Which signals matter? Logistic Regression, all three groups ({n} senders, {n_user} labeled by me)",
                 fontsize=10, x=0.01, ha="left")
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "fig_signal_importance.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()
    df = df[df.has_snippet == 1].reset_index(drop=True)
    n_user = int((df.label_source == "user").sum())
    print(f"{len(df)} senders ({int((df.y_true == 0).sum())} interested, {n_user} labeled by me)")

    res = {"all": run(df)}
    user = df[df.label_source == "user"].reset_index(drop=True)
    if user["y_true"].nunique() == 2:
        res["user_only"] = run(user)  # trained AND scored on my labels only

    for scope, r in res.items():
        print(f"\n[{scope}] baseline bal_acc {r['baseline']['bal_acc']['mean']:.3f}  AUC {r['baseline']['auc']['mean']:.3f}")
        for key in ("permutation_drop", "drop_group_retrain"):
            for g, v in r[key].items():
                print(f"  {key:20s} {g:10s} bal_acc drop {v['bal_acc']['mean']:+.3f}±{v['bal_acc']['std']:.3f}  "
                      f"AUC drop {v['auc']['mean']:+.3f}±{v['auc']['std']:.3f}  (>0 in {v['auc']['share_folds_positive']:.0%} of folds)")
    plot(res["all"], len(df), n_user)

    res["generated"] = datetime.now(timezone.utc).isoformat()
    res["n"] = {"all": len(df), "user_only": len(user), "user_interested": int((user.y_true == 0).sum())}
    with open(os.path.join(OUT_DIR, "signal_importance.json"), "w") as f:
        json.dump(to_jsonable(res), f, indent=2)
    print(f"Saved {OUT_DIR}/signal_importance.json")
