"""Aggregates raw per-message Gmail data into per-sender behavioral features:
open rate, sending frequency, and recency. Also saves a quick evidence figure."""

from datetime import datetime, timezone

import matplotlib.pyplot as plt
import pandas as pd

INPUT_PATH = "data/raw_messages.csv"
OUTPUT_PATH = "data/sender_features.csv"
FIGURE_PATH = "reports/open_rate_distribution.png"


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    now = datetime.now(timezone.utc)

    grouped = df.groupby("sender")
    features = grouped.agg(
        message_count=("message_id", "count"),
        open_rate=("is_unread", lambda s: 1 - s.mean()),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
    )

    span_days = (features["last_seen"] - features["first_seen"]).dt.total_seconds() / 86400
    features["sending_frequency"] = features["message_count"] / span_days.clip(lower=1)
    features["recency_days"] = (now - features["last_seen"]).dt.total_seconds() / 86400

    return features.drop(columns=["first_seen", "last_seen"]).reset_index()


if __name__ == "__main__":
    raw = pd.read_csv(INPUT_PATH)
    features = aggregate(raw)
    features.to_csv(OUTPUT_PATH, index=False)
    print(f"Aggregated {len(features)} senders.")
    print(f"Saved to {OUTPUT_PATH}")

    import os

    os.makedirs("reports", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(features["open_rate"], bins=20, edgecolor="black")
    plt.xlabel("Open rate")
    plt.ylabel("Number of senders")
    plt.title(f"Sender open-rate distribution (n={len(features)} senders)")
    plt.tight_layout()
    plt.savefig(FIGURE_PATH)
    print(f"Saved figure to {FIGURE_PATH}")
