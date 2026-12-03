"""Blind re-labeling checks (Cohen's kappa), done in one sitting.

One shuffled sheet mixes two samples so the labeler can't tell them apart:
  - self-consistency: a random 20% of the senders I labeled myself in round 1
    (stratified by label), re-labeled ~2 months later
  - AI agreement: a random sample of the senders the AI assistant labeled
    (label_source == "claude"), stratified by its label
Only sender + the same sample subjects are shown -- no labels. Which sample each
row came from is stored in a separate key file.

    python src/label_consistency.py sample   # writes the sheet + key
    (fill in data/blind_relabel_sheet.csv without opening sender_labels.csv)
    python src/label_consistency.py score    # kappa for each sample
    python src/label_consistency.py apply    # my blind labels replace the AI's

`apply` (Report 4 next step): for every AI-check sender I re-labeled, my label
becomes the ground truth (label_source -> "user"), whether or not it agrees
with the AI's; the AI's original label is kept in an `ai_label` column so the
agreement can always be recomputed. Self-check rows are left alone -- my
September label stays, and the flip is only reported by `score`.
After applying, re-run the main comparison:
    python src/week10_analysis.py
"""

import argparse
import json
import os
import shutil
from datetime import datetime

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS_PATH = "data/sender_labels.csv"
SHEET_PATH = "data/blind_relabel_sheet.csv"
KEY_PATH = "data/blind_relabel_key.csv"
RESULT_PATH = "reports/week10/label_consistency.json"
SELF_FRACTION = 0.20
N_AI = 40
RANDOM_STATE = 42
VALID = {"interested", "uninterested"}
ORDER = ["interested", "uninterested"]


def load_labeled() -> pd.DataFrame:
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)
    labels["label"] = labels["label"].str.strip().str.lower()
    if "label_source" not in labels:
        labels["label_source"] = "user"
    return labels[labels["label"].isin(VALID)]


def stratified(df: pd.DataFrame, n: int) -> pd.DataFrame:
    frac = min(1.0, n / len(df))
    return df.groupby("label", group_keys=False).sample(frac=frac, random_state=RANDOM_STATE)


def sample() -> None:
    if os.path.exists(SHEET_PATH):
        raise SystemExit(f"{SHEET_PATH} already exists; delete it (and the key) to redraw.")
    labeled = load_labeled()
    own = labeled[labeled["label_source"] == "user"]
    ai = labeled[labeled["label_source"] == "claude"]
    picked = pd.concat([
        stratified(own, round(SELF_FRACTION * len(own))).assign(check="self_consistency"),
        stratified(ai, N_AI).assign(check="ai_agreement"),
    ]).sample(frac=1, random_state=RANDOM_STATE)

    sheet = picked[["sender", "sample_subjects"]].copy()
    sheet["label"] = ""
    sheet.to_csv(SHEET_PATH, index=False)
    key = picked[["sender", "check", "label", "label_source"]].rename(columns={"label": "original_label"})
    key["sampled_on"] = f"{datetime.now():%Y-%m-%d}"
    key.to_csv(KEY_PATH, index=False)
    print(f"Wrote {len(sheet)} senders to {SHEET_PATH} "
          f"({(key.check == 'self_consistency').sum()} self-check, {(key.check == 'ai_agreement').sum()} AI-check, shuffled).")
    print("Label them with: interested / uninterested -- without opening sender_labels.csv.")


def kappa_block(df: pd.DataFrame) -> dict:
    kappa = cohen_kappa_score(df["original_label"], df["new_label"], labels=ORDER)
    flipped = df[df["original_label"] != df["new_label"]]
    return {
        "n": int(len(df)),
        "raw_agreement": float((df["original_label"] == df["new_label"]).mean()),
        "cohens_kappa": float(kappa),
        "confusion_original_rows_new_cols": confusion_matrix(
            df["original_label"], df["new_label"], labels=ORDER).tolist(),
        "label_order": ORDER,
        "flipped": flipped[["sender", "original_label", "new_label"]].to_dict("records"),
    }


def score() -> None:
    sheet = pd.read_csv(SHEET_PATH, keep_default_na=False)
    sheet["new_label"] = sheet["label"].str.strip().str.lower()
    sheet = sheet[sheet["new_label"].isin(VALID)]
    merged = pd.read_csv(KEY_PATH, keep_default_na=False).merge(sheet[["sender", "new_label"]], on="sender")
    if merged.empty:
        raise SystemExit("No labels found in the sheet yet.")

    result = {check: kappa_block(group) for check, group in merged.groupby("check")}
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    for check, r in result.items():
        print(f"{check:18s} n={r['n']:3d}  agreement={r['raw_agreement']:.3f}  kappa={r['cohens_kappa']:.3f}")
        for row in r["flipped"]:
            print(f"    {row['sender']}: {row['original_label']} -> {row['new_label']}")
    print(f"Saved to {RESULT_PATH}")


def apply_user_labels(new: pd.DataFrame, round_name: str) -> pd.DataFrame:
    """Write my labels (columns: sender, new_label) into sender_labels.csv for
    senders the AI labeled. Returns the rows that were changed. Backs up first.
    Shared with user_label_round.py."""
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)
    if "ai_label" not in labels:
        labels["ai_label"] = ""
    new = new[new["new_label"].isin(VALID)]
    idx = labels.index[labels["sender"].isin(new["sender"]) & (labels["label_source"] == "claude")]
    if len(idx) == 0:
        print("Nothing to apply (no AI-labeled senders with a new label; already applied?).")
        return labels.iloc[0:0]

    backup = LABELS_PATH.replace(".csv", f"_backup_{datetime.now():%Y-%m-%d_%H%M%S}.csv")
    shutil.copy(LABELS_PATH, backup)
    lookup = new.set_index("sender")["new_label"]
    before = labels.loc[idx, "label"].str.strip().str.lower()
    labels.loc[idx, "ai_label"] = before
    labels.loc[idx, "label"] = labels.loc[idx, "sender"].map(lookup)
    labels.loc[idx, "label_source"] = "user"
    labels.loc[idx, "label_round"] = round_name
    labels.to_csv(LABELS_PATH, index=False)

    changed = labels.loc[idx]
    flipped = changed[changed["ai_label"] != changed["label"]]
    print(f"Backed up to {backup}.")
    print(f"{len(changed)} AI-labeled senders now carry my label ({len(flipped)} changed):")
    for row in flipped.itertuples():
        print(f"    {row.sender}: {row.ai_label} -> {row.label}")
    counts = labels[labels["label"].isin(VALID)].groupby("label_source")["label"].value_counts()
    print("Labels by source now:\n" + counts.to_string())
    return changed


def apply() -> None:
    sheet = pd.read_csv(SHEET_PATH, keep_default_na=False)
    sheet["new_label"] = sheet["label"].str.strip().str.lower()
    key = pd.read_csv(KEY_PATH, keep_default_na=False)
    ai_rows = sheet.merge(key[key["check"] == "ai_agreement"][["sender"]], on="sender")
    if not ai_rows["new_label"].isin(VALID).any():
        raise SystemExit("No labels in the blind sheet yet -- fill it in first, then run `score`.")
    apply_user_labels(ai_rows[["sender", "new_label"]], f"blind_relabel_{datetime.now():%Y-%m-%d}")
    print("Next: python src/week10_analysis.py  (re-runs the main comparison on the updated labels)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sample", "score", "apply"])
    {"sample": sample, "score": score, "apply": apply}[parser.parse_args().step]()
