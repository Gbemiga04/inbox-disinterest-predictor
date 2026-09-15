"""Builds a CSV for manual ground-truth labeling: one row per sender with enough
context (message count, recency, sample subjects) to judge disinterest without
looking at open_rate, so the label stays independent of the rule-based baseline."""

import pandas as pd

RAW_PATH = "data/raw_messages.csv"
FEATURES_PATH = "data/sender_features.csv"
OUTPUT_PATH = "data/sender_labels.csv"
SAMPLE_SUBJECTS_PER_SENDER = 2


def sample_subjects(group: pd.DataFrame) -> str:
    subjects = (
        group.sort_values("timestamp", ascending=False)["subject"]
        .dropna()
        .head(SAMPLE_SUBJECTS_PER_SENDER)
    )
    return " | ".join(subjects)


if __name__ == "__main__":
    raw = pd.read_csv(RAW_PATH)
    features = pd.read_csv(FEATURES_PATH)

    subjects = raw.groupby("sender").apply(sample_subjects, include_groups=False)
    subjects.name = "sample_subjects"

    sheet = features.merge(subjects, on="sender").sort_values(
        "message_count", ascending=False
    )
    sheet["label"] = ""  # fill in: uninterested / interested

    sheet = sheet[
        [
            "sender",
            "sample_subjects",
            "message_count",
            "sending_frequency",
            "recency_days",
            "label",
        ]
    ]
    sheet.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(sheet)} senders to {OUTPUT_PATH}")
    print("Fill in the 'label' column with: uninterested / interested")
