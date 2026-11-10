"""Label self-consistency check (Cohen's kappa).

Step 1 -- right after a labeling round:
    python src/label_consistency.py sample
  Draws a random 20% of labeled senders (stratified by label so the rare
  "interested" class is represented) into data/relabel_sheet.csv in shuffled
  order, showing only the sender and the same sample subjects seen the first
  time -- NOT the original label.

Step 2 -- about a week later, fill in relabel_sheet.csv's `label` column without
looking at sender_labels.csv, then:
    python src/label_consistency.py score
  Reports raw agreement, Cohen's kappa, and the senders whose label flipped.
"""

import argparse
import json
import os
from datetime import datetime

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS_PATH = "data/sender_labels.csv"
RELABEL_PATH = "data/relabel_sheet.csv"
RESULT_PATH = "reports/week8/label_consistency.json"
FRACTION = 0.20
RANDOM_STATE = 42
VALID = {"interested", "uninterested"}


def load_labeled() -> pd.DataFrame:
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)
    labels["label"] = labels["label"].str.strip().str.lower()
    return labels[labels["label"].isin(VALID)]


def sample() -> None:
    if os.path.exists(RELABEL_PATH):
        raise SystemExit(f"{RELABEL_PATH} already exists; delete it first to draw a new sample.")
    labeled = load_labeled()
    picked = labeled.groupby("label", group_keys=False).sample(
        frac=FRACTION, random_state=RANDOM_STATE
    )
    sheet = picked[["sender", "sample_subjects"]].sample(frac=1, random_state=RANDOM_STATE)
    sheet["label"] = ""
    sheet["sampled_on"] = f"{datetime.now():%Y-%m-%d}"
    sheet.to_csv(RELABEL_PATH, index=False)
    print(f"Wrote {len(sheet)} of {len(labeled)} labeled senders to {RELABEL_PATH}.")
    print("Re-label them in about a week, without looking at sender_labels.csv.")


def score() -> None:
    original = load_labeled()[["sender", "label"]]
    relabel = pd.read_csv(RELABEL_PATH, keep_default_na=False)
    relabel["label"] = relabel["label"].str.strip().str.lower()
    relabel = relabel[relabel["label"].isin(VALID)]
    merged = original.merge(relabel, on="sender", suffixes=("_first", "_second"))
    if merged.empty:
        raise SystemExit("No re-labeled senders found; fill in the label column first.")

    order = ["interested", "uninterested"]
    kappa = cohen_kappa_score(merged["label_first"], merged["label_second"], labels=order)
    agreement = float((merged["label_first"] == merged["label_second"]).mean())
    flipped = merged[merged["label_first"] != merged["label_second"]]
    result = {
        "n": int(len(merged)),
        "raw_agreement": agreement,
        "cohens_kappa": float(kappa),
        "confusion_first_rows_second_cols": confusion_matrix(
            merged["label_first"], merged["label_second"], labels=order
        ).tolist(),
        "label_order": order,
        "flipped": flipped[["sender", "label_first", "label_second"]].to_dict("records"),
    }
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"n={result['n']}  agreement={agreement:.3f}  Cohen's kappa={kappa:.3f}")
    for row in result["flipped"]:
        print(f"  flipped: {row['sender']}: {row['label_first']} -> {row['label_second']}")
    print(f"Saved to {RESULT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sample", "score"])
    {"sample": sample, "score": score}[parser.parse_args().step]()
