"""Weeks 10-12 experiments.

1. Subject-line text features: behavioral / metadata / text / metadata+text /
   all, on the senders that have held-out subjects (text = MiniLM embeddings
   averaged per sender, reduced with PCA fit inside each training fold).
2. Does a model trained on ALL labels (mine + AI) agree with MY labels? Models
   are cross-validated on all 274 senders; out-of-fold predictions are then
   scored only on the 92 senders I labeled myself.
3. Significance: exact McNemar's test on paired out-of-fold predictions (model
   vs. rule), per CV repeat, plus bootstrap 95% CIs for balanced accuracy.
4. New-sender temporal test: train on senders first seen before a cutoff (with
   features from pre-cutoff mail only), test on senders that first appeared
   after it -- senders the model has never seen.
5. Operating curve: interested-sender recall vs. share of uninterested senders
   flagged, across decision thresholds, with the rule as a single point.

Writes reports/week10/results.json + figures. Run from the repo root after
text_features.py:
    python src/week10_analysis.py
"""

import json
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from aggregate_features import aggregate
from model_config import METADATA_COLUMNS
from midterm_analysis import AQUA, BLUE, GRAY, GRID, ORANGE, SURFACE, TEXT_2, metrics, style_axes
from rule_baseline import apply_rule, load_labeled_data
from text_features import load_embeddings
from train_models import FEATURE_COLUMNS, RANDOM_STATE

OUT_DIR = "reports/week10"
RAW_PATH = "data/raw_messages.csv"
N_SPLITS, N_REPEATS = 5, 10
N_PCA = 10
CUTOFF = pd.Timestamp("2026-10-15", tz="UTC")
PURPLE = "#8b5cf6"

EMB_COLUMNS = [f"emb_{i}" for i in range(384)]
FEATURE_SETS = {
    "behavioral": FEATURE_COLUMNS,
    "metadata": METADATA_COLUMNS,
    "text": EMB_COLUMNS,
    "metadata+text": METADATA_COLUMNS + EMB_COLUMNS,
    "all": FEATURE_COLUMNS + METADATA_COLUMNS + EMB_COLUMNS,
}


def make_model(kind: str, cols: list[str]) -> Pipeline:
    num = [c for c in cols if not c.startswith("emb_")]
    emb = [c for c in cols if c.startswith("emb_")]
    parts = []
    if num:
        parts.append(("num", StandardScaler(), num))
    if emb:
        parts.append(("txt", make_pipeline(PCA(n_components=N_PCA, random_state=RANDOM_STATE),
                                           StandardScaler()), emb))
    if kind == "lr":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)
    else:
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)
    return Pipeline([("pre", ColumnTransformer(parts)), ("clf", clf)])


MODEL_NAMES = {"lr": "Logistic Regression", "rf": "Random Forest"}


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


def splits(y, repeat):
    return StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE + repeat).split(np.zeros(len(y)), y)


def load_data() -> pd.DataFrame:
    df = load_labeled_data()
    df = df[df["label"].isin(["interested", "uninterested"])]
    sources = pd.read_csv("data/sender_labels.csv", keep_default_na=False)[["sender", "label_source"]]
    df = df.merge(sources, on="sender").merge(load_embeddings(), on="sender", how="left")
    df[METADATA_COLUMNS] = df[METADATA_COLUMNS].fillna(0)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 1
def text_ablation(df):
    sub = df[df["has_text"] == 1].reset_index(drop=True)
    y = sub["y_true"]
    folds = {"Rule (open_rate == 0)": []}
    folds.update({f"{MODEL_NAMES[k]} [{s}]": [] for s in FEATURE_SETS for k in MODEL_NAMES})
    for r in range(N_REPEATS):
        for tr, te in splits(y, r):
            folds["Rule (open_rate == 0)"].append(metrics(y.iloc[te], apply_rule(sub.iloc[te]).to_numpy()))
            for s, cols in FEATURE_SETS.items():
                for k in MODEL_NAMES:
                    m = make_model(k, cols).fit(sub.iloc[tr][cols], y.iloc[tr])
                    folds[f"{MODEL_NAMES[k]} [{s}]"].append(
                        metrics(y.iloc[te], m.predict(sub.iloc[te][cols]), m.predict_proba(sub.iloc[te][cols])[:, 1]))
    summary = {name: summarize(f) for name, f in folds.items()}
    info = {"n": len(sub), "n_interested": int((y == 0).sum()),
            "n_user_labeled": int((sub.label_source == "user").sum()),
            "median_text_subjects": float(sub["n_text_subjects"].median())}
    return summary, info


def text_by_label_source(df):
    """Same text subset, out-of-fold over all of it, but scored separately on
    my own labels vs. the AI-assisted labels."""
    sub = df[df["has_text"] == 1].reset_index(drop=True)
    y = sub["y_true"].to_numpy()
    rule = apply_rule(sub).to_numpy()
    masks = {"user": (sub.label_source == "user").to_numpy(), "claude": (sub.label_source == "claude").to_numpy()}
    # after my re-labeling rounds the AI-only group can end up one-class; skip it then
    masks = {s: m for s, m in masks.items() if len(set(y[m])) == 2}
    out = {"Rule (open_rate == 0)": {s: {k: float(v) for k, v in metrics(y[m], rule[m]).items()}
                                     for s, m in masks.items()}}
    for set_name in ("metadata", "text", "all"):
        per = {s: [] for s in masks}
        for r in range(N_REPEATS):
            proba = oof_predictions(sub, "lr", FEATURE_SETS[set_name], r)
            pred = (proba > 0.5).astype(int)
            for s, m in masks.items():
                per[s].append(metrics(y[m], pred[m], proba[m]))
        out[f"Logistic Regression [{set_name}]"] = {s: summarize(v) for s, v in per.items()}
    out["n"] = {s: int(m.sum()) for s, m in masks.items()}
    out["n_interested"] = {s: int((y[m] == 0).sum()) for s, m in masks.items()}
    return out


def plot_text_ablation(summary):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    groups = list(FEATURE_SETS)
    x = np.arange(len(groups))
    w = 0.36
    for k, (key, color) in enumerate((("lr", ORANGE), ("rf", AQUA))):
        vals = [summary[f"{MODEL_NAMES[key]} [{g}]"]["balanced_accuracy"] for g in groups]
        ax.bar(x + (k - 0.5) * w, [v["mean"] for v in vals], w, yerr=[v["std"] for v in vals], color=color,
               label=MODEL_NAMES[key], error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
    ax.axhline(summary["Rule (open_rate == 0)"]["balanced_accuracy"]["mean"], color=BLUE, lw=1.4,
               label="Rule (open_rate == 0)")
    ax.axhline(0.5, color=GRAY, ls="--", lw=1.2, label="Majority (always uninterested)")
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Balanced accuracy")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(OUT_DIR, "fig_text_ablation.png"), dpi=200)
    plt.close(fig)
    print(f"  saved {OUT_DIR}/fig_text_ablation.png")


# ---------------------------------------------------------------- 2 + 3 + 5
def oof_predictions(df, kind, cols, repeat):
    y = df["y_true"]
    proba = np.zeros(len(df))
    for tr, te in splits(y, repeat):
        m = make_model(kind, cols).fit(df.iloc[tr][cols], y.iloc[tr])
        proba[te] = m.predict_proba(df.iloc[te][cols])[:, 1]
    return proba


def mcnemar(y, pred_a, pred_b):
    a_right, b_right = pred_a == y, pred_b == y
    b = int((a_right & ~b_right).sum())  # A right, B wrong
    c = int((~a_right & b_right).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"model_right_rule_wrong": b, "rule_right_model_wrong": c, "p_value": float(p)}


def bootstrap_ci(y, pred, n=2000):
    rng = np.random.default_rng(RANDOM_STATE)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            stats.append(balanced_accuracy_score(y[idx], pred[idx]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def paired_bootstrap_diff(y, pred_model, pred_rule, n=2000):
    """95% CI for balanced_accuracy(model) - balanced_accuracy(rule) on the same resampled senders."""
    rng = np.random.default_rng(RANDOM_STATE)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            diffs.append(balanced_accuracy_score(y[idx], pred_model[idx]) - balanced_accuracy_score(y[idx], pred_rule[idx]))
    diffs = np.array(diffs)
    return {"mean_diff": float(diffs.mean()), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "share_diff_le_0": float((diffs <= 0).mean())}


def classwise_mcnemar(y, pred_model, pred_rule):
    """McNemar within each true class = paired test of each class's recall."""
    out = {}
    for cls, name in ((0, "interested"), (1, "uninterested")):
        m = y == cls
        out[name] = mcnemar(y[m], pred_model[m], pred_rule[m])
    return out


def paired_tests(df):
    """Train on all labels; evaluate on all, on my labels only, and on AI labels only."""
    y = df["y_true"].to_numpy()
    rule = apply_rule(df).to_numpy()
    candidates = {"Logistic Regression [metadata]": ("lr", METADATA_COLUMNS),
                  "Logistic Regression [combined]": ("lr", FEATURE_COLUMNS + METADATA_COLUMNS)}
    subsets = {"all": np.ones(len(df), bool), "user": (df.label_source == "user").to_numpy(),
               "claude": (df.label_source == "claude").to_numpy()}
    subsets = {s: m for s, m in subsets.items() if len(set(y[m])) == 2}
    out, oof_store = {}, {}
    for name, (kind, cols) in candidates.items():
        per_repeat = {s: [] for s in subsets}
        for r in range(N_REPEATS):
            proba = oof_predictions(df, kind, cols, r)
            if r == 0:
                oof_store[name] = proba
            pred = (proba > 0.5).astype(int)
            for s, mask in subsets.items():
                per_repeat[s].append({**metrics(y[mask], pred[mask], proba[mask]),
                                      **mcnemar(y[mask], pred[mask], rule[mask])})
        out[name] = {}
        for s, mask in subsets.items():
            reps = per_repeat[s]
            pred0 = (oof_store[name] > 0.5).astype(int)
            out[name][s] = {
                "n": int(mask.sum()), "n_interested": int((y[mask] == 0).sum()),
                "balanced_accuracy": {"mean": float(np.mean([x["balanced_accuracy"] for x in reps])),
                                      "std_over_repeats": float(np.std([x["balanced_accuracy"] for x in reps]))},
                "recall_interested": float(np.mean([x["recall_interested"] for x in reps])),
                "recall_uninterested": float(np.mean([x["recall_uninterested"] for x in reps])),
                "roc_auc": float(np.mean([x.get("roc_auc", np.nan) for x in reps])),
                "bal_acc_repeat0": float(balanced_accuracy_score(y[mask], pred0[mask])),
                "bal_acc_95ci_repeat0": bootstrap_ci(y[mask], pred0[mask]),
                "bal_acc_diff_vs_rule_repeat0": paired_bootstrap_diff(y[mask], pred0[mask], rule[mask]),
                "classwise_mcnemar_repeat0": classwise_mcnemar(y[mask], pred0[mask], rule[mask]),
                "mcnemar_repeat0": {k: reps[0][k] for k in ("model_right_rule_wrong", "rule_right_model_wrong", "p_value")},
                "mcnemar_median_p": float(np.median([x["p_value"] for x in reps])),
                "mcnemar_share_p_below_0.05": float(np.mean([x["p_value"] < 0.05 for x in reps])),
            }
    rule_out = {s: {**{k: float(v) for k, v in metrics(y[m], rule[m]).items()},
                    "bal_acc_95ci": bootstrap_ci(y[m], rule[m]), "n": int(m.sum())}
                for s, m in subsets.items()}
    return out, rule_out, oof_store


def operating_curve(df, proba):
    y = df["y_true"].to_numpy()
    rule = apply_rule(df).to_numpy()
    thresholds = np.linspace(0.01, 0.99, 99)
    rows = []
    for t in thresholds:
        pred = (proba > t).astype(int)
        rows.append({"threshold": float(t),
                     "recall_interested": float(((pred == 0) & (y == 0)).sum() / (y == 0).sum()),
                     "share_uninterested_flagged": float(((pred == 1) & (y == 1)).sum() / (y == 1).sum())})
    curve = pd.DataFrame(rows)
    rule_pt = {"recall_interested": float(((rule == 0) & (y == 0)).sum() / (y == 0).sum()),
               "share_uninterested_flagged": float(((rule == 1) & (y == 1)).sum() / (y == 1).sum())}
    ok = curve[curve.recall_interested >= 0.90]
    at90 = ok.sort_values("share_uninterested_flagged").iloc[-1].to_dict() if len(ok) else None
    # Model at the rule's interested recall: how many more uninterested does it catch?
    match = curve[curve.recall_interested >= rule_pt["recall_interested"]]
    at_rule = match.sort_values("share_uninterested_flagged").iloc[-1].to_dict() if len(match) else None

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(curve.share_uninterested_flagged, curve.recall_interested, color=ORANGE, lw=2,
            label="Live model (Log. Reg., behavioral + metadata), all thresholds")
    ax.scatter([rule_pt["share_uninterested_flagged"]], [rule_pt["recall_interested"]], color=BLUE, s=60,
               zorder=3, label="Rule (open_rate == 0)")
    d = curve.iloc[(curve.threshold - 0.5).abs().argmin()]
    ax.scatter([d.share_uninterested_flagged], [d.recall_interested], color=ORANGE, s=60, zorder=3,
               edgecolor="white", label="Model at default threshold 0.5")
    if at90:
        ax.scatter([at90["share_uninterested_flagged"]], [at90["recall_interested"]], marker="D", color=PURPLE,
                   s=50, zorder=3, label=f"Model at threshold {at90['threshold']:.2f} (≥90% interested kept)")
    ax.set_xlabel("Share of uninterested senders flagged (higher = more cleanup)")
    ax.set_ylabel("Share of interested senders left alone")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    style_axes(ax)
    save(fig, "fig_operating_curve.png")
    return {"rule": rule_pt, "model_at_0.5": d.to_dict(), "model_at_90pct_interested": at90,
            "model_at_rule_interested_recall": at_rule}


# ---------------------------------------------------------------- 4
def new_sender_test(df):
    raw = pd.read_csv(RAW_PATH)
    raw["ts"] = pd.to_datetime(raw["timestamp"], utc=True)
    first_seen = raw.groupby("sender")["ts"].min()
    labeled = df.set_index("sender")
    train_senders = [s for s in labeled.index if first_seen[s] < CUTOFF]
    test_senders = [s for s in labeled.index if first_seen[s] >= CUTOFF]

    before = raw[(raw.ts < CUTOFF) & raw.sender.isin(train_senders)].drop(columns="ts")
    after = raw[raw.sender.isin(test_senders)].drop(columns="ts")
    f_train = aggregate(before, now=CUTOFF.to_pydatetime())
    f_test = aggregate(after, now=raw.ts.max().to_pydatetime())
    lab = labeled[["y_true", "label_source"]]
    tr = f_train.merge(lab, left_on="sender", right_index=True)
    te = f_test.merge(lab, left_on="sender", right_index=True)

    res = {"cutoff": str(CUTOFF.date()), "n_train": len(tr), "n_test": len(te),
           "n_test_interested": int((te.y_true == 0).sum()),
           "test_label_sources": te.label_source.value_counts().to_dict(),
           "Majority (always uninterested)": metrics(te.y_true, np.ones(len(te), int)),
           "Rule (open_rate == 0)": metrics(te.y_true, apply_rule(te).to_numpy())}
    for name, (kind, cols) in {"Logistic Regression [behavioral]": ("lr", FEATURE_COLUMNS),
                               "Logistic Regression [metadata]": ("lr", METADATA_COLUMNS),
                               "Logistic Regression [combined]": ("lr", FEATURE_COLUMNS + METADATA_COLUMNS),
                               "Random Forest [combined]": ("rf", FEATURE_COLUMNS + METADATA_COLUMNS)}.items():
        m = make_model(kind, cols).fit(tr[cols], tr.y_true)
        res[name] = metrics(te.y_true, m.predict(te[cols]), m.predict_proba(te[cols])[:, 1])
    res = {k: ({kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) and k not in ("test_label_sources",) else v)
           for k, v in res.items()}
    return res


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=OUT_DIR,
                        help="where results.json + figures go (reports/week10 holds Report 4's numbers)")
    OUT_DIR = parser.parse_args().out_dir
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()
    print(f"{len(df)} labeled senders; {int(df.has_text.sum())} with held-out subject text")

    print("\n[1] Text ablation")
    text_summary, text_info = text_ablation(df)
    print(f"  subset: {text_info}")
    for name, s in text_summary.items():
        print(f"  {name:40s} bal_acc {s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.2f}"
              f"  int_recall {s['recall_interested']['mean']:.3f}")
    plot_text_ablation(text_summary)

    print("\n[1b] Text subset scored by label source")
    text_src = text_by_label_source(df)
    for name, v in text_src.items():
        if name.startswith(("Rule", "Logistic")):
            for src, r in v.items():
                ba = r["balanced_accuracy"]["mean"] if isinstance(r["balanced_accuracy"], dict) else r["balanced_accuracy"]
                ri = r["recall_interested"]["mean"] if isinstance(r["recall_interested"], dict) else r["recall_interested"]
                print(f"  {name:36s} {src:6s} bal_acc {ba:.3f} int_rec {ri:.3f}")
    print(f"  n={text_src['n']} interested={text_src['n_interested']}")

    print("\n[2+3] Train on all labels; paired tests vs. rule")
    paired, rule_out, oof = paired_tests(df)
    for name, by_subset in paired.items():
        for s, r in by_subset.items():
            print(f"  {name:32s} eval={s:6s} n={r['n']:3d} bal_acc {r['balanced_accuracy']['mean']:.3f} "
                  f"CI {r['bal_acc_95ci_repeat0'][0]:.2f}-{r['bal_acc_95ci_repeat0'][1]:.2f}  "
                  f"int_rec {r['recall_interested']:.2f}  McNemar {r['mcnemar_repeat0']}  median p {r['mcnemar_median_p']:.4f}")
            print(f"      repeat0 bal_acc {r['bal_acc_repeat0']:.3f}  diff vs rule {r['bal_acc_diff_vs_rule_repeat0']}")
            print(f"      class-wise McNemar {r['classwise_mcnemar_repeat0']}")
    for s, r in rule_out.items():
        print(f"  Rule eval={s:6s} bal_acc {r['balanced_accuracy']:.3f} CI {r['bal_acc_95ci'][0]:.2f}-{r['bal_acc_95ci'][1]:.2f} int_rec {r['recall_interested']:.2f}")

    print("\n[5] Operating curve")
    op = operating_curve(df, oof["Logistic Regression [combined]"])
    print(f"  {op}")

    print("\n[4] New-sender temporal test")
    ns = new_sender_test(df)
    for k, v in ns.items():
        print(f"  {k}: {v}")

    results = {"generated": datetime.now(timezone.utc).isoformat(), "n_senders": len(df),
               "text_ablation": {"info": text_info, "summary": text_summary, "by_label_source": text_src},
               "train_all_paired": paired, "rule": rule_out, "operating_curve": op, "new_sender_test": ns}
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(to_jsonable(results), f, indent=2)
    print(f"\nSaved {OUT_DIR}/results.json")
