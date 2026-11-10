"""Aggregates raw per-message Gmail data into per-sender features.

Behavioral (the original midterm feature set): open rate, sending frequency,
recency, message count.

Added in Weeks 8-9 (metadata Gmail already attaches to every message, so they
are available at prediction time for any sender):
  - share of the sender's mail in each Gmail tab (Promotions / Updates / Social /
    Forums / Primary) and the share Gmail marked IMPORTANT
  - share of the sender's mail carrying a List-Unsubscribe header (bulk mail)
  - sender type: no-reply style address, free-mail personal domain, and how many
    distinct addresses in this inbox share the sender's domain

Also saves a quick evidence figure."""

import re
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import pandas as pd

INPUT_PATH = "data/raw_messages.csv"
OUTPUT_PATH = "data/sender_features.csv"
FIGURE_PATH = "reports/open_rate_distribution.png"

CATEGORY_LABELS = {
    "share_promotions": "CATEGORY_PROMOTIONS",
    "share_updates": "CATEGORY_UPDATES",
    "share_social": "CATEGORY_SOCIAL",
    "share_forums": "CATEGORY_FORUMS",
}
NON_PRIMARY = set(CATEGORY_LABELS.values())

NOREPLY_PATTERN = re.compile(r"no-?reply|do-?not-?reply|notifications?|mailer-daemon|alerts?")
FREEMAIL_DOMAINS = {
    "gmail.com", "googlemail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "live.com", "icloud.com", "me.com", "aol.com", "proton.me", "protonmail.com",
}


def _label_set(labels) -> set[str]:
    return set(str(labels).split(",")) if isinstance(labels, str) and labels else set()


def add_message_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Per-message 0/1 columns that aggregate into the per-sender shares."""
    label_sets = df["labels"].apply(_label_set) if "labels" in df else pd.Series([set()] * len(df))
    for column, label in CATEGORY_LABELS.items():
        df[column] = label_sets.apply(lambda s, label=label: label in s).astype(float)
    df["share_primary"] = label_sets.apply(lambda s: not (s & NON_PRIMARY)).astype(float)
    df["share_important"] = label_sets.apply(lambda s: "IMPORTANT" in s).astype(float)
    if "has_unsubscribe" in df:
        df["share_unsubscribe"] = df["has_unsubscribe"].astype(str).str.lower().eq("true").astype(float)
    else:  # snapshots pulled before the List-Unsubscribe header was requested
        df["share_unsubscribe"] = float("nan")
    return df


def sender_type_features(senders: pd.Series) -> pd.DataFrame:
    local = senders.str.split("@").str[0].fillna("")
    domain = senders.str.split("@").str[-1].fillna("")
    # Registrable-ish domain (last two labels) so news.shein.com and shein.com group together.
    base_domain = domain.str.split(".").str[-2:].str.join(".")
    return pd.DataFrame(
        {
            "sender": senders,
            "is_noreply": local.str.contains(NOREPLY_PATTERN).astype(int),
            "is_freemail": domain.isin(FREEMAIL_DOMAINS).astype(int),
            "domain_sender_count": base_domain.map(base_domain.value_counts()),
        }
    )


SHARE_COLUMNS = [*CATEGORY_LABELS, "share_primary", "share_important", "share_unsubscribe"]


def aggregate(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """`now` is the reference time for recency_days; pass the pull time when
    re-aggregating a saved snapshot so recency isn't measured from today."""
    df = add_message_flags(df.copy())
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    now = now or datetime.now(timezone.utc)

    grouped = df.groupby("sender")
    features = grouped.agg(
        message_count=("message_id", "count"),
        open_rate=("is_unread", lambda s: 1 - s.mean()),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
        **{column: (column, "mean") for column in SHARE_COLUMNS},
    )

    span_days = (features["last_seen"] - features["first_seen"]).dt.total_seconds() / 86400
    features["sending_frequency"] = features["message_count"] / span_days.clip(lower=1)
    features["recency_days"] = (now - features["last_seen"]).dt.total_seconds() / 86400

    features = features.drop(columns=["first_seen", "last_seen"]).reset_index()
    return features.merge(sender_type_features(features["sender"]), on="sender")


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
