"""Flask dashboard with two views:

- /            Live view: senders scored by the trained model against
               whatever was last pulled from Gmail (data/live_predictions.csv),
               ranked by predicted disinterest -- "who should I unsubscribe
               from." Populated by clicking Refresh, which re-pulls Gmail via
               live_predict.refresh_and_predict().
- /evaluation  Model evaluation view: Random Forest vs. rule baseline vs.
               hand-labeled ground truth on the original 92-sender labeled
               set. Model predictions are out-of-fold (5-fold stratified CV,
               same splits as train_models.py), so every sender is predicted
               by a model that never saw its label.
"""

import os
from functools import lru_cache

from flask import Flask, jsonify, redirect, render_template_string, request, url_for
from google.auth.exceptions import RefreshError
from googleapiclient.errors import HttpError
from sklearn.model_selection import cross_val_predict

from live_predict import (
    DEFAULT_PULL_COUNT, LIVE_PATH, MIN_MESSAGES, label_predictions, refresh_and_predict,
)
from rule_baseline import apply_rule, load_labeled_data
from rule_baseline import FEATURES_PATH, LABELS_PATH
from train_models import (
    FEATURE_COLUMNS, baseline_scores_as_dict, cross_validated_scores, make_cv,
    make_random_forest,
)

import pandas as pd

app = Flask(__name__)
app.secret_key = "dev"

BASE_STYLE = """
    body { font-family: -apple-system, Segoe UI, Arial, sans-serif; margin: 2rem; color: #1a1a1a; }
    h1 { margin-bottom: 0.2rem; }
    .subtitle { color: #555; margin-top: 0; }
    .nav { margin-bottom: 1rem; }
    .nav a { margin-right: 1rem; color: #1a5fb4; text-decoration: none; font-size: 0.9rem; }
    .summary { display: flex; gap: 2rem; margin: 1.5rem 0; align-items: stretch; flex-wrap: wrap; }
    .card { background: #f4f4f6; border-radius: 8px; padding: 1rem 1.5rem; }
    .card .value { font-size: 1.6rem; font-weight: 700; }
    .card .label { color: #555; font-size: 0.85rem; }
    table { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
    th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid #e2e2e2; }
    th { background: #fafafa; position: sticky; top: 0; }
    tr.disagree { background: #fff7e6; }
    .pill { padding: 2px 8px; border-radius: 10px; font-size: 0.78rem; }
    .pill.uninterested { background: #fde2e2; color: #a12a2a; }
    .pill.interested { background: #e1f3e5; color: #1f7a35; }
    .pill.unlabeled, .pill.insufficient { background: #eee; color: #666; }
    .pill.unsub { background: #e3ecfb; color: #1a5fb4; }
    .bar { background: #eee; border-radius: 4px; height: 8px; width: 80px; overflow: hidden; display: inline-block; vertical-align: middle; }
    .bar-fill { display: block; background: #a12a2a; height: 100%; }
    .refresh-btn { background: #1a5fb4; color: white; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-size: 0.9rem; }
    .empty { color: #666; padding: 2rem 0; }
    .error { background: #fde2e2; color: #a12a2a; padding: 0.75rem 1rem; border-radius: 6px; margin-bottom: 1rem; font-size: 0.9rem; }
    .stale { color: #888; font-size: 0.85rem; }
"""

LIVE_TEMPLATE = """
<!doctype html>
<html>
<head><title>Inbox Disinterest Predictor</title><style>{{ style }}</style></head>
<body>
  <div class="nav"><a href="/">Live predictions</a><a href="/evaluation">Model evaluation</a></div>
  <h1>Inbox Disinterest Predictor</h1>
  <p class="subtitle">Live senders ranked by predicted disinterest -- candidates to unsubscribe from.</p>

  {% if error %}<div class="error">{{ error }}</div>{% endif %}

  <form action="/refresh" method="post" style="margin-bottom: 1rem;">
    <button class="refresh-btn" type="submit">Refresh from Gmail</button>
    {% if refreshed_at %}<span class="stale">Last refreshed {{ refreshed_at }} ({{ n }} senders)</span>{% endif %}
  </form>

  {% if not has_data %}
  <p class="empty">No live data yet. Click "Refresh from Gmail" to pull your inbox and score it.</p>
  {% else %}
  <div class="summary">
    <div class="card"><div class="value">{{ n_flagged }}</div><div class="label">Senders flagged Likely Uninterested</div></div>
    <div class="card"><div class="value">{{ n_unsub }}</div><div class="label">Flagged senders with a one-click unsubscribe link</div></div>
    <div class="card"><div class="value">{{ n_insufficient }}</div><div class="label">Not scored: fewer than {{ min_messages }} messages</div></div>
    <div class="card"><div class="value">{{ n_labeled }}</div><div class="label">Of {{ n }} senders have a hand-assigned ground-truth label</div></div>
  </div>

  <table>
    <tr>
      <th>Sender</th><th>Msgs</th><th>Open rate</th><th>Recency (days)</th>
      <th>Predicted</th><th>Confidence</th><th>Unsubscribe</th><th>Known label</th>
    </tr>
    {% for row in rows %}
    <tr>
      <td>{{ row.sender }}</td>
      <td>{{ row.message_count }}</td>
      <td>{{ '%.2f' % row.open_rate }}</td>
      <td>{{ '%.1f' % row.recency_days }}</td>
      <td><span class="pill {{ row.model_label }}">{{ row.model_label }}</span></td>
      <td>{% if row.model_label == 'insufficient' %}<span class="stale">n/a</span>{% else %}<span class="bar"><span class="bar-fill" style="width: {{ (row.model_proba * 100) | round(0) }}%;"></span></span> {{ '%.0f' % (row.model_proba * 100) }}%{% endif %}</td>
      <td>{% if row.has_unsubscribe %}<span class="pill unsub">available</span>{% endif %}</td>
      <td><span class="pill {{ row.known_label }}">{{ row.known_label }}</span></td>
    </tr>
    {% endfor %}
  </table>
  {% endif %}
</body>
</html>
"""

EVAL_TEMPLATE = """
<!doctype html>
<html>
<head><title>Inbox Disinterest Predictor</title><style>{{ style }}</style></head>
<body>
  <div class="nav"><a href="/">Live predictions</a><a href="/evaluation">Model evaluation</a></div>
  <h1>Inbox Disinterest Predictor</h1>
  <p class="subtitle">Random Forest predictions vs. rule baseline vs. hand-labeled ground truth ({{ n }} senders).
    Model predictions are out-of-fold ({{ n_folds }}-fold stratified CV): each sender is predicted by a model that never saw its label.</p>

  <div class="summary">
    {% for key, name in [('rule', 'Rule (open_rate == 0)'), ('model', 'Random Forest')] %}
    <div class="card">
      <div class="value">{{ '%.1f' % metrics[key].f1[0] }}%</div>
      <div class="label">{{ name }} F1 <span class="stale">&plusmn; {{ '%.1f' % metrics[key].f1[1] }}</span></div>
      <div class="label">Accuracy {{ '%.1f' % metrics[key].accuracy[0] }}% <span class="stale">&plusmn; {{ '%.1f' % metrics[key].accuracy[1] }}</span></div>
    </div>
    {% endfor %}
    <div class="card"><div class="value">{{ n_disagree }}</div><div class="label">Senders where rule and model disagree</div></div>
  </div>
  <p class="stale">Mean &plusmn; std across folds; positive class = uninterested.</p>

  <table>
    <tr>
      <th>Sender</th><th>Msgs</th><th>Open rate</th><th>Send freq</th><th>Recency (days)</th>
      <th>Ground truth</th><th>Rule</th><th>Model</th>
    </tr>
    {% for row in rows %}
    <tr class="{{ 'disagree' if row.rule_pred != row.model_pred else '' }}">
      <td>{{ row.sender }}</td>
      <td>{{ row.message_count }}</td>
      <td>{{ '%.2f' % row.open_rate }}</td>
      <td>{{ '%.2f' % row.sending_frequency }}</td>
      <td>{{ '%.1f' % row.recency_days }}</td>
      <td><span class="pill {{ row.label }}">{{ row.label }}</span></td>
      <td><span class="pill {{ row.rule_label }}">{{ row.rule_label }}</span></td>
      <td><span class="pill {{ row.model_label }}">{{ row.model_label }}</span></td>
    </tr>
    {% endfor %}
  </table>
</body>
</html>
"""


def build_eval_data():
    # 10 forest fits per call; cache until the feature/label files change.
    return _build_eval_data(os.path.getmtime(FEATURES_PATH), os.path.getmtime(LABELS_PATH))


@lru_cache(maxsize=1)
def _build_eval_data(_features_mtime, _labels_mtime):
    df = load_labeled_data()
    X = df[FEATURE_COLUMNS]
    y = df["y_true"]

    df["rule_pred"] = apply_rule(df)
    df["model_pred"] = cross_val_predict(make_random_forest(), X, y, cv=make_cv())
    df["label"] = df["y_true"].map({1: "uninterested", 0: "interested"})
    df["rule_label"] = df["rule_pred"].map({1: "uninterested", 0: "interested"})
    df["model_label"] = df["model_pred"].map({1: "uninterested", 0: "interested"})

    # Per-fold mean +/- std, matching the numbers train_models.py prints and
    # Progress Report 1 cites.
    rule_scores = baseline_scores_as_dict(df)
    model_scores = cross_validated_scores(make_random_forest(), X, y)
    metrics = {
        name: {m: (scores[m].mean() * 100, scores[m].std() * 100) for m in ("accuracy", "f1")}
        for name, scores in (("rule", rule_scores), ("model", model_scores))
    }
    n_disagree = int((df["rule_pred"] != df["model_pred"]).sum())

    df = df.sort_values("message_count", ascending=False)
    return df, metrics, n_disagree

# Chrome extension popup/background poll these; extension origin needs CORS.
API_PATHS = ("/api/predictions", "/api/refresh")


@app.after_request
def add_cors_headers(response):
    if request.path in API_PATHS:
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route("/api/predictions", methods=["OPTIONS"])
@app.route("/api/refresh", methods=["OPTIONS"])
def api_preflight():
    return "", 204


def load_live_df():
    if not os.path.exists(LIVE_PATH):
        return None
    df = pd.read_csv(LIVE_PATH)
    # recomputed rather than read, so CSVs written before the label column existed still load
    df["model_label"] = label_predictions(df)
    df["known_label"] = df["label"].fillna("unlabeled")
    df["_unscored"] = df["model_label"] == "insufficient"
    df = df.sort_values(["_unscored", "model_proba"], ascending=[True, False])
    return df.drop(columns="_unscored")


def do_refresh():
    """Runs the live Gmail pull + scoring. Returns (ok, message, http_status)."""
    try:
        df = refresh_and_predict(DEFAULT_PULL_COUNT)
    except FileNotFoundError:
        return False, "credentials.json not found -- see README for Gmail API setup.", 500
    except RefreshError:
        return False, (
            "Gmail token expired or revoked. Run 'python src/gmail_auth.py' "
            "from the repo root to re-authenticate, then try again."
        ), 401
    except HttpError as e:
        if e.resp.status == 403:
            return False, "Gmail API rate limit hit. Wait a minute and try again.", 429
        return False, f"Gmail API error ({e.resp.status}). Try again shortly.", 502
    return True, f"Scored {len(df)} senders.", 200


@app.route("/")
def index():
    error = request.args.get("error")
    df = load_live_df()
    if df is None:
        return render_template_string(
            LIVE_TEMPLATE, style=BASE_STYLE, has_data=False, error=error
        )

    flagged = df["model_label"] == "uninterested"
    n_flagged = int(flagged.sum())
    n_unsub = int((flagged & df["has_unsubscribe"]).sum())
    n_insufficient = int((df["model_label"] == "insufficient").sum())
    n_labeled = int(df["label"].notna().sum())
    refreshed_at = df["refreshed_at"].iloc[0] if len(df) else None

    return render_template_string(
        LIVE_TEMPLATE,
        style=BASE_STYLE,
        has_data=True,
        error=error,
        rows=df.to_dict("records"),
        n=len(df),
        n_flagged=n_flagged,
        n_unsub=n_unsub,
        n_insufficient=n_insufficient,
        min_messages=MIN_MESSAGES,
        n_labeled=n_labeled,
        refreshed_at=refreshed_at,
    )


@app.route("/refresh", methods=["POST"])
def refresh():
    ok, message, _ = do_refresh()
    return redirect(url_for("index", error=None if ok else message))


@app.route("/api/predictions")
def api_predictions():
    df = load_live_df()
    if df is None:
        return jsonify({"has_data": False, "n": 0, "rows": []})

    cols = [
        "sender", "message_count", "open_rate", "recency_days",
        "model_proba", "model_label", "has_unsubscribe", "known_label",
    ]
    flagged = df["model_label"] == "uninterested"
    return jsonify({
        "has_data": True,
        "n": len(df),
        "n_flagged": int(flagged.sum()),
        "n_unsub": int((flagged & df["has_unsubscribe"]).sum()),
        "n_insufficient": int((df["model_label"] == "insufficient").sum()),
        "refreshed_at": df["refreshed_at"].iloc[0] if len(df) else None,
        "rows": df[cols].to_dict("records"),
    })


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    ok, message, status = do_refresh()
    return jsonify({"status": "ok" if ok else "error", "message": message}), status


@app.route("/evaluation")
def evaluation():
    df, metrics, n_disagree = build_eval_data()
    return render_template_string(
        EVAL_TEMPLATE,
        style=BASE_STYLE,
        rows=df.to_dict("records"),
        n=len(df),
        n_folds=make_cv().get_n_splits(),
        metrics=metrics,
        n_disagree=n_disagree,
    )


if __name__ == "__main__":
    app.run(debug=False, port=5050)
