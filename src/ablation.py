"""Progressive feature ablation for Logistic Regression: starts from open_rate
alone (roughly the baseline's signal, but continuous instead of thresholded)
and adds one feature at a time, to see whether the extra behavioral signals
help or just add noise given the small labeled sample (research question 2)."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rule_baseline import load_labeled_data
from train_models import RANDOM_STATE, cross_validated_scores, print_scores

FEATURE_ORDER = ["open_rate", "sending_frequency", "recency_days", "message_count"]

if __name__ == "__main__":
    df = load_labeled_data()
    y = df["y_true"]

    for i in range(1, len(FEATURE_ORDER) + 1):
        features = FEATURE_ORDER[:i]
        X = df[features]
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE),
        )
        scores = cross_validated_scores(model, X, y)
        print_scores(f"LogReg with {features}", scores)
