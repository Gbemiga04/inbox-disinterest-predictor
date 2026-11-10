"""Trains Logistic Regression and Random Forest classifiers on sender-level
behavioral features and compares them to the rule_baseline via stratified
cross-validation (n=92 senders is too small for a single held-out split to be
reliable). Also reports per-feature contribution for the ablation question."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rule_baseline import apply_rule, load_labeled_data

FEATURE_COLUMNS = ["open_rate", "sending_frequency", "recency_days", "message_count"]
N_FOLDS = 5
RANDOM_STATE = 42
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

  
def make_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE
    )


def cross_validated_scores(model, X: pd.DataFrame, y: pd.Series) -> dict:
    results = cross_validate(model, X, y, cv=make_cv(), scoring=SCORING)
    return {metric: results[f"test_{metric}"] for metric in SCORING}


def print_scores(name: str, scores: dict) -> None:
    print(f"-- {name} ({N_FOLDS}-fold CV) --")
    for metric, values in scores.items():
        print(f"  {metric:10s}: {values.mean():.3f} (+/- {values.std():.3f})")
    print()


def baseline_scores_as_dict(df: pd.DataFrame) -> dict:
    # Baseline is a fixed rule, not fit per fold, but scored per-fold for a fair
    # apples-to-apples comparison against the CV'd models on the same splits.
    cv = make_cv()
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    scores = {metric: [] for metric in ["accuracy", "precision", "recall", "f1"]}
    y = df["y_true"]
    for _, test_idx in cv.split(df, y):
        fold = df.iloc[test_idx]
        y_true = fold["y_true"]
        y_pred = apply_rule(fold)
        scores["accuracy"].append(accuracy_score(y_true, y_pred))
        scores["precision"].append(precision_score(y_true, y_pred, zero_division=0))
        scores["recall"].append(recall_score(y_true, y_pred, zero_division=0))
        scores["f1"].append(f1_score(y_true, y_pred, zero_division=0))
    return {metric: np.array(values) for metric, values in scores.items()}


if __name__ == "__main__":
    df = load_labeled_data()
    X = df[FEATURE_COLUMNS]
    y = df["y_true"]

    print(f"Training on {len(df)} labeled senders "
          f"({int(y.sum())} uninterested / {int((1 - y).sum())} interested).")
    print()

    print_scores("Rule baseline (open_rate == 0)", baseline_scores_as_dict(df))

    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE),
    )
    print_scores("Logistic Regression", cross_validated_scores(logreg, X, y))

    rf = make_random_forest()
    print_scores("Random Forest", cross_validated_scores(rf, X, y))

    # Feature ablation: fit each model on all labeled data to inspect which
    # signals drive the prediction (research question 2).
    logreg.fit(X, y)
    coefs = logreg.named_steps["logisticregression"].coef_[0]
    print("Logistic Regression standardized coefficients (higher = more predictive of uninterested):")
    for feature, coef in sorted(zip(FEATURE_COLUMNS, coefs), key=lambda p: -abs(p[1])):
        print(f"  {feature:20s}: {coef:+.3f}")
    print()

    rf.fit(X, y)
    print("Random Forest feature importances:")
    for feature, importance in sorted(
        zip(FEATURE_COLUMNS, rf.feature_importances_), key=lambda p: -p[1]
    ):
        print(f"  {feature:20s}: {importance:.3f}")
