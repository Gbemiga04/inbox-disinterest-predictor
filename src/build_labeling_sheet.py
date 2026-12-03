"""Builds/updates the CSV for manual ground-truth labeling: one row per sender with
enough context (message count, recency, sample subjects) to judge disinterest
without looking at open_rate, so the label stays independent of the rule-based
baseline.

Safe to re-run: existing labels AND the sample subjects that were shown when each
sender was labeled are kept as-is (those shown subjects must later be excluded
from subject-text features to avoid circularity). Only senders not yet in the
sheet are appended, with a blank label. A timestamped backup is written first.

Labeling criterion (keep it identical across rounds): a sender is "interested"
if I would want to keep receiving its email and would notice if it stopped;
otherwise "uninterested"."""

import os
import shutil
from datetime import datetime

import pandas as pd

RAW_PATH = "data/raw_messages.csv"
FEATURES_PATH = "data/sender_features.csv"
OUTPUT_PATH = "data/sender_labels.csv"
SAMPLE_SUBJECTS_PER_SENDER = 2
SHEET_COLUMNS = [
    "sender", "sample_subjects", "message_count", "sending_frequency",
    "recency_days", "label", "label_round", "label_source",
]


def sample_subjects(group: pd.DataFrame) -> str:
    subjects = (
        group.sort_values("timestamp", ascending=False)["subject"]
        .dropna()
        .head(SAMPLE_SUBJECTS_PER_SENDER)
    )
    return " | ".join(subjects)


def build_sheet(raw: pd.DataFrame, features: pd.DataFrame, existing: pd.DataFrame | None,
                round_name: str) -> pd.DataFrame:
    subjects = raw.groupby("sender").apply(sample_subjects, include_groups=False)
    subjects.name = "sample_subjects"
    fresh = features.merge(subjects, on="sender")[
        ["sender", "sample_subjects", "message_count", "sending_frequency", "recency_days"]
    ]

    if existing is None or existing.empty:
        fresh["label"] = ""
        fresh["label_round"] = round_name
        fresh["label_source"] = ""
        return fresh.sort_values("message_count", ascending=False)[SHEET_COLUMNS]

    existing = existing.copy()
    if "label_round" not in existing:
        existing["label_round"] = "round1"
    if "label_source" not in existing:  # who assigned the label: user / claude
        existing["label_source"] = existing["label"].map(lambda v: "user" if v else "")
    new = fresh[~fresh["sender"].isin(existing["sender"])].copy()
    new["label"] = ""
    new["label_round"] = round_name
    new["label_source"] = ""
    new = new.sort_values("message_count", ascending=False)
    # keep any extra bookkeeping columns (e.g. ai_label from label_consistency.py apply)
    extra = [c for c in existing.columns if c not in SHEET_COLUMNS]
    for c in extra:
        new[c] = ""
    return pd.concat([existing[SHEET_COLUMNS + extra], new[SHEET_COLUMNS + extra]], ignore_index=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--round", default=f"round_{datetime.now():%Y-%m-%d}",
                        help="Tag stored on newly added rows")
    args = parser.parse_args()

    raw = pd.read_csv(RAW_PATH)
    features = pd.read_csv(FEATURES_PATH)
    existing = None
    if os.path.exists(OUTPUT_PATH):
        backup = OUTPUT_PATH.replace(".csv", f"_backup_{datetime.now():%Y-%m-%d_%H%M%S}.csv")
        shutil.copy(OUTPUT_PATH, backup)
        print(f"Backed up existing labels to {backup}")
        existing = pd.read_csv(OUTPUT_PATH, keep_default_na=False)

    sheet = build_sheet(raw, features, existing, args.round)
    sheet.to_csv(OUTPUT_PATH, index=False)
    n_blank = int((sheet["label"].astype(str).str.strip() == "").sum())
    print(f"Wrote {len(sheet)} senders to {OUTPUT_PATH} ({n_blank} still need a label).")
    print("Fill in the 'label' column with: uninterested / interested")
