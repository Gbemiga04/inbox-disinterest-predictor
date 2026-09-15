"""Generic threshold rule baseline: flags a sender as Likely Uninterested if
open_rate is 0 (never opened), mirroring the fixed "unopened in the last N
messages" rules used by off-the-shelf inbox declutter tools. This is what the
trained model has to beat."""

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

FEATURES_PATH = "data/sender_features.csv"
LABELS_PATH = "data/sender_labels.csv"


def load_labeled_data() -> pd.DataFrame:
    features = pd.read_csv(FEATURES_PATH)
    labels = pd.read_csv(LABELS_PATH)[["sender", "label"]].dropna()
    merged = features.merge(labels, on="sender")
    merged["y_true"] = (merged["label"] == "uninterested").astype(int)
    return merged


def apply_rule(df: pd.DataFrame) -> pd.Series:
    return (df["open_rate"] == 0).astype(int)


if __name__ == "__main__":
    df = load_labeled_data()
    y_true = df["y_true"]
    y_pred = apply_rule(df)

    print(f"Evaluated on {len(df)} labeled senders.")
    print()
    print("Confusion matrix (rows=true, cols=pred; 1=uninterested, 0=interested):")
    print(confusion_matrix(y_true, y_pred))
    print()
    print(classification_report(y_true, y_pred, target_names=["interested", "uninterested"]))
