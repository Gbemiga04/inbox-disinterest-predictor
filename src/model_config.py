"""The model the live dashboard / Chrome extension use, in one place.

Chosen from the Weeks 8-12 experiments (reports/week8, reports/week10):
Logistic Regression on the behavioral + Gmail-metadata features. It matched or
beat every other model on balanced accuracy and interested-sender recall, is
fast to refit on every refresh, and its coefficients are readable. Subject-line
embeddings are not used live: they did help in week10, but only ~half the
senders have subjects left once the ones shown during labeling are excluded,
and the labels were made from reading subjects, so the gain may be partly
circular. Body snippets are evaluated in snippet_analysis.py.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_models import FEATURE_COLUMNS, RANDOM_STATE

METADATA_COLUMNS = [
    "share_promotions", "share_updates", "share_social", "share_primary",
    "share_important", "share_unsubscribe", "is_noreply", "is_freemail",
    "domain_sender_count",
]
LIVE_FEATURE_COLUMNS = FEATURE_COLUMNS + METADATA_COLUMNS
LIVE_MODEL_NAME = "Logistic Regression (behavioral + Gmail metadata)"

# Live features must describe the same time window as the training features
# (all mail since 2026-09-01 at the 2026-11-10 pull, i.e. ~70 days), otherwise
# recency / frequency / open rate are on different scales at scoring time.
TRAINING_WINDOW_DAYS = 70


def make_live_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
    )
