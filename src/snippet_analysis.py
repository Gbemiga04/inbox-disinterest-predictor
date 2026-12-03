"""Do body snippets help? (Final-weeks experiment, follows week10_analysis.py.)

Text = MiniLM embeddings of Gmail body snippets, averaged per sender
(snippet_features.py), reduced to N_PCA components with PCA fit inside each
training fold only. Same CV protocol as week10 (5-fold stratified x 10 repeats).

1. Ablation on every labeled sender with a snippet: rule vs. behavioral /
   metadata / combined (= the live model's features) / snippet / metadata+snippet
   / combined+snippet, Logistic Regression and Random Forest.
2. Subjects vs. snippets, head to head, on the senders that also have held-out
   subject text (the week10 text subset).
3. Scored by label source: out-of-fold over everyone, scored separately on my
   own labels and on the AI-assisted ones.
4. Paired comparison: combined+snippet vs. combined (the live model) and vs.
   the rule -- paired bootstrap CI of the balanced-accuracy difference, plus
   class-wise McNemar.
5. Strict variant: drop the snippets of the messages whose subjects were shown
   during labeling.
6. New-sender test (same cutoff as week10): train on senders first seen before
   2026-10-15 using only their pre-cutoff mail and snippets; test on senders
   first seen after it.

Writes reports/final/snippet_results.json + fig_snippet_ablation.png.
    python src/backfill_snippets.py   # once
    python src/snippet_analysis.py
"""

import json
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from aggregate_features import aggregate
from midterm_analysis import AQUA, BLUE, GRAY, GRID, ORANGE, SURFACE, TEXT_2, metrics, style_axes
from model_config import METADATA_COLUMNS
from rule_baseline import apply_rule, load_labeled_data
from snippet_features import SNIP_COLUMNS, load_messages, sender_embeddings
from text_features import load_embeddings
from train_models import FEATURE_COLUMNS, RANDOM_STATE
from week10_analysis import (
    CUTOFF, EMB_COLUMNS, MODEL_NAMES, N_PCA, N_REPEATS, bootstrap_ci, classwise_mcnemar,
    paired_bootstrap_diff, splits, summarize, to_jsonable,
)

OUT_DIR = "reports/final"
COMBINED = FEATURE_COLUMNS + METADATA_COLUMNS
FEATURE_SETS = {
    "behavioral": FEATURE_COLUMNS,
    "metadata": METADATA_COLUMNS,
    "combined": COMBINED,
    "snippet": SNIP_COLUMNS,
    "metadata+snippet": METADATA_COLUMNS + SNIP_COLUMNS,
    "combined+snippet": COMBINED + SNIP_COLUMNS,
}
RULE = "Rule (open_rate == 0)"


def make_model(kind: str, cols: list[str]) -> Pipeline:
    """Numeric features scaled; each text block (subject emb_*, snippet snip_*)
    gets its own in-fold PCA."""
    parts = []
    num = [c for c in cols if not c.startswith(("emb_", "snip_"))]
    if num:
        parts.append(("num", StandardScaler(), num))
    for prefix in ("emb_", "snip_"):
        block = [c for c in cols if c.startswith(prefix)]
        if block:
            parts.append((prefix.rstrip("_"), make_pipeline(PCA(n_components=N_PCA, random_state=RANDOM_STATE),
                                                            StandardScaler()), block))
    if kind == "lr":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)
    else:
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)
    return Pipeline([("pre", ColumnTransformer(parts)), ("clf", clf)])


def load_data(exclude_shown: bool = False) -> pd.DataFrame:
    df = load_labeled_data()
    df = df[df["label"].isin(["interested", "uninterested"])]
    labels = pd.read_csv("data/sender_labels.csv", keep_default_na=False)
    df = df.merge(labels[["sender", "label_source"]], on="sender")
    snips = sender_embeddings(load_messages(), exclude_shown=exclude_shown, labels=labels)
    df = df.merge(snips, on="sender", how="left").merge(load_embeddings(), on="sender", how="left")
    df[METADATA_COLUMNS] = df[METADATA_COLUMNS].fillna(0)
    df["has_snippet"] = df["has_snippet"].fillna(0).astype(int)
    df["has_text"] = df["has_text"].fillna(0).astype(int)
    return df.reset_index(drop=True)


def cv_ablation(sub: pd.DataFrame, feature_sets: dict) -> dict:
    y = sub["y_true"]
    folds = {RULE: []}
    folds.update({f"{MODEL_NAMES[k]} [{s}]": [] for s in feature_sets for k in MODEL_NAMES})
    for r in range(N_REPEATS):
        for tr, te in splits(y, r):
            folds[RULE].append(metrics(y.iloc[te], apply_rule(sub.iloc[te]).to_numpy()))
            for s, cols in feature_sets.items():
                for k in MODEL_NAMES:
                    m = make_model(k, cols).fit(sub.iloc[tr][cols], y.iloc[tr])
                    folds[f"{MODEL_NAMES[k]} [{s}]"].append(
                        metrics(y.iloc[te], m.predict(sub.iloc[te][cols]), m.predict_proba(sub.iloc[te][cols])[:, 1]))
    return {name: summarize(f) for name, f in folds.items()}


def oof(df, cols, repeat, kind="lr"):
    y = df["y_true"]
    proba = np.zeros(len(df))
    for tr, te in splits(y, repeat):
        proba[te] = make_model(kind, cols).fit(df.iloc[tr][cols], y.iloc[tr]).predict_proba(df.iloc[te][cols])[:, 1]
    return proba


def masks_for(df):
    return {"all": np.ones(len(df), bool),
            "user": (df.label_source == "user").to_numpy(),
            "claude": (df.label_source == "claude").to_numpy()}


def by_label_source(df, set_names=("combined", "snippet", "combined+snippet")):
    y = df["y_true"].to_numpy()
    rule = apply_rule(df).to_numpy()
    masks = {k: v for k, v in masks_for(df).items() if k != "all" and len(set(y[v])) == 2}
    out = {RULE: {s: {k: float(v) for k, v in metrics(y[m], rule[m]).items()} for s, m in masks.items()}}
    for name in set_names:
        per = {s: [] for s in masks}
        for r in range(N_REPEATS):
            proba = oof(df, FEATURE_SETS[name], r)
            pred = (proba > 0.5).astype(int)
            for s, m in masks.items():
                per[s].append(metrics(y[m], pred[m], proba[m]))
        out[f"Logistic Regression [{name}]"] = {s: summarize(v) for s, v in per.items()}
    out["n"] = {s: int(m.sum()) for s, m in masks.items()}
    out["n_interested"] = {s: int((y[m] == 0).sum()) for s, m in masks.items()}
    return out


def paired_comparison(df):
    """combined+snippet vs. combined (live model) and vs. rule, repeat 0 OOF."""
    y = df["y_true"].to_numpy()
    rule = apply_rule(df).to_numpy()
    p_live = (oof(df, COMBINED, 0) > 0.5).astype(int)
    p_snip = (oof(df, COMBINED + SNIP_COLUMNS, 0) > 0.5).astype(int)
    out = {}
    for s, m in masks_for(df).items():
        if not m.any() or len(set(y[m])) < 2:
            continue
        out[s] = {
            "n": int(m.sum()), "n_interested": int((y[m] == 0).sum()),
            "combined": {**{k: float(v) for k, v in metrics(y[m], p_live[m]).items()},
                         "bal_acc_95ci": bootstrap_ci(y[m], p_live[m])},
            "combined+snippet": {**{k: float(v) for k, v in metrics(y[m], p_snip[m]).items()},
                                 "bal_acc_95ci": bootstrap_ci(y[m], p_snip[m])},
            "snippet_vs_combined": paired_bootstrap_diff(y[m], p_snip[m], p_live[m]),
            "snippet_vs_combined_classwise_mcnemar": classwise_mcnemar(y[m], p_snip[m], p_live[m]),
            "snippet_vs_rule": paired_bootstrap_diff(y[m], p_snip[m], rule[m]),
        }
    return out


def new_sender_test(df):
    msgs = load_messages()
    msgs["ts"] = pd.to_datetime(msgs["timestamp"], utc=True)
    first_seen = msgs.groupby("sender")["ts"].min()
    lab = df.set_index("sender")[["y_true", "label_source"]]
    train_s = [s for s in lab.index if first_seen.get(s, CUTOFF) < CUTOFF]
    test_s = [s for s in lab.index if first_seen.get(s, CUTOFF) >= CUTOFF]
    before = msgs[(msgs.ts < CUTOFF) & msgs.sender.isin(train_s)].drop(columns="ts")
    after = msgs[msgs.sender.isin(test_s)].drop(columns="ts")

    def build(part, now):
        f = aggregate(part.drop(columns="snippet"), now=now).merge(sender_embeddings(part), on="sender")
        f[METADATA_COLUMNS] = f[METADATA_COLUMNS].fillna(0)
        return f.merge(lab, left_on="sender", right_index=True)

    tr = build(before, CUTOFF.to_pydatetime())
    te = build(after, msgs.ts.max().to_pydatetime())
    res = {"cutoff": str(CUTOFF.date()), "n_train": len(tr), "n_test": len(te),
           "n_test_interested": int((te.y_true == 0).sum()),
           "test_label_sources": te.label_source.value_counts().to_dict(),
           RULE: metrics(te.y_true, apply_rule(te).to_numpy())}
    for name in ("metadata", "combined", "snippet", "metadata+snippet", "combined+snippet"):
        cols = FEATURE_SETS[name]
        m = make_model("lr", cols).fit(tr[cols], tr.y_true)
        res[f"Logistic Regression [{name}]"] = metrics(te.y_true, m.predict(te[cols]), m.predict_proba(te[cols])[:, 1])
    return res


def plot(summary, n):
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    groups = list(FEATURE_SETS)
    x = np.arange(len(groups))
    w = 0.36
    for k, (key, color) in enumerate((("lr", ORANGE), ("rf", AQUA))):
        vals = [summary[f"{MODEL_NAMES[key]} [{g}]"]["balanced_accuracy"] for g in groups]
        ax.bar(x + (k - 0.5) * w, [v["mean"] for v in vals], w, yerr=[v["std"] for v in vals], color=color,
               label=MODEL_NAMES[key], error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
    ax.axhline(summary[RULE]["balanced_accuracy"]["mean"], color=BLUE, lw=1.4, label=RULE)
    ax.axhline(0.5, color=GRAY, ls="--", lw=1.2, label="Majority (always uninterested)")
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title(f"Feature sets with and without body snippets ({n} labeled senders)", fontsize=10, loc="left")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    path = os.path.join(OUT_DIR, "fig_snippet_ablation.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


def show(summary, keys=None):
    for name, s in summary.items():
        if keys and not any(k in name for k in keys):
            continue
        print(f"  {name:42s} bal_acc {s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.2f}"
              f"  int_rec {s['recall_interested']['mean']:.2f}  unint_rec {s['recall_uninterested']['mean']:.2f}")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()
    sub = df[df.has_snippet == 1].reset_index(drop=True)
    info = {"n_labeled": len(df), "n_with_snippet": len(sub), "n_interested": int((sub.y_true == 0).sum()),
            "n_user_labeled": int((sub.label_source == "user").sum()),
            "median_snippets": float(sub.n_snippets.median())}
    print(f"{info}")

    print("\n[1] Ablation (all senders with a snippet)")
    ablation = cv_ablation(sub, FEATURE_SETS)
    show(ablation)
    plot(ablation, len(sub))

    print("\n[2] Subjects vs. snippets (senders with held-out subject text)")
    both = sub[sub.has_text == 1].reset_index(drop=True)
    head2head = cv_ablation(both, {"subject": EMB_COLUMNS, "snippet": SNIP_COLUMNS,
                                   "subject+snippet": EMB_COLUMNS + SNIP_COLUMNS,
                                   "combined+snippet": COMBINED + SNIP_COLUMNS})
    show(head2head, keys=("Rule", "Logistic"))
    print(f"  n={len(both)}")

    print("\n[3] By label source")
    src = by_label_source(sub)
    for name, v in src.items():
        if name.startswith(("Rule", "Logistic")):
            for s, r in v.items():
                ba = r["balanced_accuracy"]["mean"] if isinstance(r["balanced_accuracy"], dict) else r["balanced_accuracy"]
                ri = r["recall_interested"]["mean"] if isinstance(r["recall_interested"], dict) else r["recall_interested"]
                print(f"  {name:40s} {s:6s} bal_acc {ba:.3f} int_rec {ri:.2f}")
    print(f"  n={src['n']} interested={src['n_interested']}")

    print("\n[4] Paired: combined+snippet vs. combined (live) and vs. rule")
    paired = paired_comparison(sub)
    for s, r in paired.items():
        print(f"  {s:6s} n={r['n']:3d}  live {r['combined']['balanced_accuracy']:.3f}  "
              f"+snippet {r['combined+snippet']['balanced_accuracy']:.3f}  "
              f"diff {r['snippet_vs_combined']['mean_diff']:+.3f} CI {r['snippet_vs_combined']['ci95']}  "
              f"vs rule {r['snippet_vs_rule']['mean_diff']:+.3f} CI {r['snippet_vs_rule']['ci95']}")

    print("\n[5] Strict: snippets of shown-subject messages removed")
    strict_df = load_data(exclude_shown=True)
    strict_sub = strict_df[strict_df.has_snippet == 1].reset_index(drop=True)
    strict = cv_ablation(strict_sub, {k: FEATURE_SETS[k] for k in ("combined", "snippet", "combined+snippet")})
    show(strict, keys=("Rule", "Logistic"))
    print(f"  n={len(strict_sub)}")

    print("\n[6] New-sender test")
    ns = new_sender_test(df)
    for k, v in ns.items():
        if isinstance(v, dict) and "balanced_accuracy" in v:
            print(f"  {k:42s} bal_acc {v['balanced_accuracy']:.3f}  int_rec {v['recall_interested']:.2f}")
        else:
            print(f"  {k}: {v}")

    results = {"generated": datetime.now(timezone.utc).isoformat(), "info": info,
               "ablation": ablation, "subject_vs_snippet": {"n": len(both), "summary": head2head},
               "by_label_source": src, "paired": paired,
               "strict_exclude_shown": {"n": len(strict_sub), "summary": strict},
               "new_sender_test": ns}
    with open(os.path.join(OUT_DIR, "snippet_results.json"), "w") as f:
        json.dump(to_jsonable(results), f, indent=2)
    print(f"\nSaved {OUT_DIR}/snippet_results.json")
