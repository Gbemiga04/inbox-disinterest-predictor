"""Live prediction pipeline: pulls fresh Gmail metadata, recomputes sender
features, and scores every sender the model has ever seen -- labeled or not.
This is the infrastructure behind the dashboard's "Refresh from Gmail" button:
the model only needs the 92 hand-labeled senders to *fit*, then it scores
whatever comes back from the live pull, labeled or brand new.

Senders that are themselves in the labeled set are scored out-of-fold (by the
CV fold model that never saw their label), so their confidence isn't inflated
by the model having memorized them."""

from datetime import datetime, timezone

import pandas as pd

from aggregate_features import aggregate
from pull_messages import pull_messages
from rule_baseline import LABELS_PATH, apply_rule, load_labeled_data
from train_models import FEATURE_COLUMNS, make_cv, make_random_forest

LIVE_PATH = "data/live_predictions.csv"
# Kept separate from data/raw_messages.csv, which is the training snapshot that
# sender_features.csv / sender_labels.csv were built from -- a live refresh
# must never overwrite it.
LIVE_RAW_PATH = "data/live_messages.csv"
# Matches the 300-message pull the training features were built from, so
# window-dependent features (recency_days, sending_frequency) are on the same
# scale at scoring time as at fit time. pull_messages retries with backoff,
# which is what made the earlier 403 rate-limit errors go away.
DEFAULT_PULL_COUNT = 300
# A single message gives the model almost nothing: sending_frequency is
# always 1.0 and open_rate is either 0 or 1. Such senders are reported as
# "insufficient" rather than given a confident-looking flag.
MIN_MESSAGES = 2


def label_predictions(df: pd.DataFrame) -> pd.Series:
    labels = df["model_pred"].map({1: "uninterested", 0: "interested"})
    return labels.where(df["message_count"] >= MIN_MESSAGES, "insufficient")


def score_senders(features: pd.DataFrame) -> pd.Series:
    """P(uninterested) for each live sender. The model is fit on the
    hand-labeled sample only (data/sender_labels.csv), not on live data -- live
    senders are scored, not learned from, until they get hand-labeled too."""
    labeled = load_labeled_data()
    X_train, y_train = labeled[FEATURE_COLUMNS], labeled["y_true"]
    X_live = features[FEATURE_COLUMNS]

    full_model = make_random_forest().fit(X_train, y_train)
    proba = pd.Series(full_model.predict_proba(X_live)[:, 1], index=features.index)

    for train_idx, test_idx in make_cv().split(X_train, y_train):
        held_out = features["sender"].isin(labeled["sender"].iloc[test_idx])
        if held_out.any():
            fold_model = make_random_forest().fit(
                X_train.iloc[train_idx], y_train.iloc[train_idx]
            )
            proba[held_out] = fold_model.predict_proba(X_live[held_out])[:, 1]
    return proba


def refresh_and_predict(count: int = DEFAULT_PULL_COUNT) -> pd.DataFrame:
    raw = pull_messages(count)
    raw.to_csv(LIVE_RAW_PATH, index=False)

    features = aggregate(raw)

    features["model_proba"] = score_senders(features)
    # same decision as RandomForestClassifier.predict (argmax, ties -> class 0)
    features["model_pred"] = (features["model_proba"] > 0.5).astype(int)
    features["rule_pred"] = apply_rule(features)
    features["model_label"] = label_predictions(features)

    unsub = raw.groupby("sender")["has_unsubscribe"].max().rename("has_unsubscribe")
    features = features.merge(unsub, on="sender", how="left")
    features["has_unsubscribe"] = features["has_unsubscribe"].fillna(False)

    known_labels = pd.read_csv(LABELS_PATH)[["sender", "label"]]
    features = features.merge(known_labels, on="sender", how="left")

    features["refreshed_at"] = datetime.now(timezone.utc).isoformat()
    features = features.sort_values("model_proba", ascending=False)
    features.to_csv(LIVE_PATH, index=False)
    return features


if __name__ == "__main__":
    df = refresh_and_predict()
    print(f"Scored {len(df)} senders ({len(df) - df['label'].isna().sum()} with known labels).")
    print(df["model_label"].value_counts().to_string())
    print(f"Saved to {LIVE_PATH}")
