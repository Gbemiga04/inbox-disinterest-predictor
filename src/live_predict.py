"""Live prediction pipeline: pulls fresh Gmail metadata, recomputes sender
features, and scores every sender in the pull -- labeled or not. This is the
infrastructure behind the dashboard's "Refresh from Gmail" button and the
Chrome extension: the model is fit on the labeled senders, then scores
whatever comes back from the live pull, including brand-new senders.

The pull covers the same ~70-day window the training features were built from
(model_config.TRAINING_WINDOW_DAYS), so window-dependent features like recency,
frequency and open rate are on the same scale at scoring time as at fit time.

Senders that are themselves in the labeled set are scored out-of-fold (by the
CV fold model that never saw their label), so their confidence isn't inflated
by the model having memorized them."""

import os
from datetime import datetime, timezone
from urllib.parse import quote

import pandas as pd

from aggregate_features import aggregate
from model_config import (
    LIVE_FEATURE_COLUMNS, LIVE_MODEL_NAME, TRAINING_WINDOW_DAYS, make_live_model,
)
from pull_messages import fetch_metadata, gmail_service, list_message_ids, to_row
from rule_baseline import LABELS_PATH, apply_rule, load_labeled_data
from thresholds import DEFAULT_THRESHOLD
from train_models import make_cv

LIVE_PATH = "data/live_predictions.csv"
# Kept separate from data/raw_messages.csv, which is the training snapshot that
# sender_features.csv / sender_labels.csv were built from -- a live refresh
# must never overwrite it.
LIVE_RAW_PATH = "data/live_messages.csv"
# Per-message metadata that never changes after delivery (sender, subject,
# headers, Gmail category). Only messages not in the cache are fetched; read
# state is refreshed every time from a cheap "is:unread" ID listing.
MESSAGE_CACHE_PATH = "data/message_cache.csv"
LIVE_QUERY = f"newer_than:{TRAINING_WINDOW_DAYS}d"
MAX_LIVE_MESSAGES = 8000
# Kept for backwards compatibility with callers that pass a count.
DEFAULT_PULL_COUNT = MAX_LIVE_MESSAGES
# A single message gives the model almost nothing: sending_frequency is
# always 1.0 and open_rate is either 0 or 1. Such senders are reported as
# "insufficient" rather than given a confident-looking flag.
MIN_MESSAGES = 2


def label_predictions(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.Series:
    """Flag a sender when P(uninterested) > threshold (see thresholds.py for the
    presets the dashboard / extension offer)."""
    labels = (df["model_proba"] > threshold).map({True: "uninterested", False: "interested"})
    return labels.where(df["message_count"] >= MIN_MESSAGES, "insufficient")


def gmail_search_link(sender: str) -> str:
    return f"https://mail.google.com/mail/u/0/#search/{quote('from:' + sender)}"


def score_senders(features: pd.DataFrame) -> pd.Series:
    """P(uninterested) for each live sender. The model is fit on the labeled
    senders only (data/sender_labels.csv), not on live data -- live senders are
    scored, not learned from, until they get labeled too."""
    labeled = load_labeled_data()
    labeled = labeled[labeled["label"].isin(["interested", "uninterested"])].reset_index(drop=True)
    labeled[LIVE_FEATURE_COLUMNS] = labeled[LIVE_FEATURE_COLUMNS].fillna(0)
    X_train, y_train = labeled[LIVE_FEATURE_COLUMNS], labeled["y_true"]
    X_live = features[LIVE_FEATURE_COLUMNS].fillna(0)

    full_model = make_live_model().fit(X_train, y_train)
    proba = pd.Series(full_model.predict_proba(X_live)[:, 1], index=features.index)

    for train_idx, test_idx in make_cv().split(X_train, y_train):
        held_out = features["sender"].isin(labeled["sender"].iloc[test_idx])
        if held_out.any():
            fold_model = make_live_model().fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            proba[held_out] = fold_model.predict_proba(X_live[held_out])[:, 1]
    return proba


def sender_details(raw: pd.DataFrame) -> pd.DataFrame:
    """Display name (most common) and newest http(s) unsubscribe link per sender."""
    raw = raw.sort_values("timestamp", ascending=False)
    out = raw.groupby("sender").agg(has_unsubscribe=("has_unsubscribe", "max"))
    if "sender_name" in raw:
        out["sender_name"] = raw.groupby("sender")["sender_name"].agg(
            lambda s: s.dropna().mode().iat[0] if s.notna().any() else "")
    if "unsubscribe_link" in raw:
        links = raw[raw["unsubscribe_link"].fillna("") != ""]
        out["unsubscribe_link"] = links.groupby("sender")["unsubscribe_link"].first()
    return out.reset_index()


def pull_live_window(count: int = MAX_LIVE_MESSAGES) -> pd.DataFrame:
    """Incremental pull of the live window: list IDs (cheap), fetch metadata
    only for uncached messages, and take read state from an is:unread listing."""
    service = gmail_service()
    ids = list_message_ids(service, count, LIVE_QUERY)
    unread = set(list_message_ids(service, count, f"{LIVE_QUERY} is:unread"))

    cache = (pd.read_csv(MESSAGE_CACHE_PATH, dtype={"message_id": str})
             if os.path.exists(MESSAGE_CACHE_PATH) else pd.DataFrame(columns=["message_id"]))
    new_ids = [i for i in ids if i not in set(cache["message_id"])]
    if new_ids:
        fetched = fetch_metadata(service, new_ids)
        new_rows = pd.DataFrame([to_row(fetched[i]) for i in new_ids if i in fetched])
        cache = pd.concat([cache, new_rows], ignore_index=True).drop_duplicates("message_id", keep="last")
        cache.to_csv(MESSAGE_CACHE_PATH, index=False)

    raw = cache[cache["message_id"].isin(ids)].copy()
    raw["is_unread"] = raw["message_id"].isin(unread)
    print(f"Live window: {len(ids)} messages ({len(new_ids)} newly fetched, {len(unread)} unread).")
    return raw


def refresh_and_predict(count: int = MAX_LIVE_MESSAGES) -> pd.DataFrame:
    raw = pull_live_window(count)
    raw.to_csv(LIVE_RAW_PATH, index=False)

    features = aggregate(raw)
    features["model_proba"] = score_senders(features)
    features["model_pred"] = (features["model_proba"] > DEFAULT_THRESHOLD).astype(int)
    features["rule_pred"] = apply_rule(features)
    features["model_label"] = label_predictions(features)

    features = features.merge(sender_details(raw), on="sender", how="left")
    features["has_unsubscribe"] = features["has_unsubscribe"].fillna(False).astype(bool)
    for col in ("sender_name", "unsubscribe_link"):
        features[col] = features.get(col, pd.Series(dtype=str)).fillna("")
    features["gmail_link"] = features["sender"].map(gmail_search_link)

    known_labels = pd.read_csv(LABELS_PATH)[["sender", "label"]]
    features = features.merge(known_labels, on="sender", how="left")

    features["model_name"] = LIVE_MODEL_NAME
    features["refreshed_at"] = datetime.now(timezone.utc).isoformat()
    features = features.sort_values("model_proba", ascending=False)
    features.to_csv(LIVE_PATH, index=False)
    return features


if __name__ == "__main__":
    df = refresh_and_predict()
    print(f"Scored {len(df)} senders ({len(df) - df['label'].isna().sum()} with known labels).")
    print(df["model_label"].value_counts().to_string())
    print(f"Saved to {LIVE_PATH}")
