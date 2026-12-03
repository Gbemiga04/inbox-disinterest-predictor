"""Flask dashboard with two views:

- /            Live view: senders scored by the trained model against
               whatever was last pulled from Gmail (data/live_predictions.csv),
               ranked by predicted disinterest -- "who should I unsubscribe
               from." Populated by clicking Refresh, which re-pulls Gmail via
               live_predict.refresh_and_predict().
- Both views have a threshold control (thresholds.py): flag a sender when
               P(uninterested) > t, with presets "Default (0.50)" and
               "Protect 90% of interested" read off the out-of-fold
               operating curve, plus a slider for any other value.
- /evaluation  Model evaluation view: the live model (model_config) vs. the
               rule baseline vs. ground-truth labels on every labeled sender.
               Model predictions are out-of-fold (5-fold stratified CV, same
               splits as train_models.py), so every sender is predicted by a
               model that never saw its label.
"""

import os
from functools import lru_cache

from flask import Flask, jsonify, redirect, render_template_string, request, url_for
from google.auth.exceptions import RefreshError
from googleapiclient.errors import HttpError
from sklearn.model_selection import cross_val_predict

from live_predict import (
    DEFAULT_PULL_COUNT, LIVE_PATH, MIN_MESSAGES, gmail_search_link, label_predictions,
    refresh_and_predict,
)
import thresholds
from rule_baseline import apply_rule, load_labeled_data
from rule_baseline import FEATURES_PATH, LABELS_PATH
from sklearn.metrics import balanced_accuracy_score, recall_score

from model_config import (
    LIVE_FEATURE_COLUMNS, LIVE_MODEL_NAME, TRAINING_WINDOW_DAYS, make_live_model,
)
from train_models import make_cv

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
    .addr { color: #777; font-size: 0.78rem; display: block; }
    a.sender-link { color: #1a1a1a; text-decoration: none; }
    a.sender-link:hover { text-decoration: underline; }
    a.unsub-link { color: #1a5fb4; font-size: 0.85rem; }
    .threshold { background: #f4f4f6; border-radius: 8px; padding: 0.75rem 1rem; margin: 1rem 0; font-size: 0.9rem; }
    .threshold form { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; margin: 0; }
    .threshold select, .threshold button { font-size: 0.85rem; padding: 4px 8px; }
    .threshold input[type=range] { width: 180px; vertical-align: middle; }
    .threshold .tradeoff { color: #444; margin-top: 0.4rem; }
"""

# Shared by both pages. The preset <select> and the slider are one control:
# picking a preset moves the slider; dragging the slider switches to "custom".
THRESHOLD_CONTROL = """
<div class="threshold">
  <form method="get">
    <label>Flagging threshold:
      <select name="preset" id="preset" onchange="pickPreset(this)">
        {% for p in presets %}<option value="{{ p.id }}" data-t="{{ p.threshold }}" {{ 'selected' if p.id == preset_id }}>{{ p.name }} (t = {{ '%.2f' % p.threshold }})</option>{% endfor %}
        <option value="custom" {{ 'selected' if preset_id == 'custom' }}>Custom</option>
      </select>
    </label>
    <label><input type="range" name="threshold" id="threshold" min="0.05" max="0.95" step="0.01" value="{{ '%.2f' % threshold }}"
      oninput="document.getElementById('tval').textContent = Number(this.value).toFixed(2); document.getElementById('preset').value = 'custom';">
      t = <b id="tval">{{ '%.2f' % threshold }}</b></label>
    <button type="submit">Apply</button>
  </form>
  <div class="tradeoff">Flag a sender when P(uninterested) &gt; {{ '%.2f' % threshold }}. On held-out labeled senders this
    leaves <b>{{ '%.0f' % (point.recall_interested * 100) }}%</b> of interested senders alone and flags
    <b>{{ '%.0f' % (point.share_uninterested_flagged * 100) }}%</b> of uninterested ones
    (rule: {{ '%.0f' % (rule_point.recall_interested * 100) }}% / {{ '%.0f' % (rule_point.share_uninterested_flagged * 100) }}%).
    <span class="stale">Thresholds are picked on the same out-of-fold predictions, so these figures are slightly optimistic.</span></div>
</div>
<script>
function pickPreset(sel) {
  const opt = sel.options[sel.selectedIndex];
  if (!opt.dataset.t) return;
  const slider = document.getElementById('threshold');
  slider.value = opt.dataset.t;
  document.getElementById('tval').textContent = Number(opt.dataset.t).toFixed(2);
  sel.form.submit();
}
</script>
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
    <div class="stale" style="margin-top: 0.4rem;">Covers the last {{ window_days }} days of mail; only new messages are downloaded (about 10 seconds once cached). Model: {{ model_name }}.</div>
  </form>

  {% if not has_data %}
  <p class="empty">No live data yet. Click "Refresh from Gmail" to pull your inbox and score it.</p>
  {% else %}
  {{ threshold_control | safe }}
  <div class="summary">
    <div class="card"><div class="value">{{ n_flagged }}</div><div class="label">Senders flagged Likely Uninterested</div></div>
    <div class="card"><div class="value">{{ n_unsub }}</div><div class="label">Flagged senders with an unsubscribe link</div></div>
    <div class="card"><div class="value">{{ n_insufficient }}</div><div class="label">Not scored: fewer than {{ min_messages }} messages</div></div>
    <div class="card"><div class="value">{{ n_labeled }}</div><div class="label">Of {{ n }} senders have a hand-assigned ground-truth label</div></div>
  </div>

  <table>
    <tr>
      <th>Sender</th><th>Msgs</th><th>Open rate</th><th>Recency (days)</th>
      <th>Predicted</th><th>P(uninterested)</th><th>Unsubscribe</th><th>Known label</th>
    </tr>
    {% for row in rows %}
    <tr>
      <td><a class="sender-link" href="{{ row.gmail_link }}" target="_blank" rel="noopener" title="Open this sender's mail in Gmail">{{ row.sender_name or row.sender }}</a><span class="addr">{{ row.sender }}</span></td>
      <td>{{ row.message_count }}</td>
      <td>{{ '%.2f' % row.open_rate }}</td>
      <td>{{ '%.1f' % row.recency_days }}</td>
      <td><span class="pill {{ row.model_label }}">{{ row.model_label }}</span></td>
      <td>{% if row.model_label == 'insufficient' %}<span class="stale">n/a</span>{% else %}<span class="bar"><span class="bar-fill" style="width: {{ (row.model_proba * 100) | round(0) }}%;"></span></span> {{ '%.0f' % (row.model_proba * 100) }}%{% endif %}</td>
      <td>{% if row.unsubscribe_link %}<a class="unsub-link" href="{{ row.unsubscribe_link }}" target="_blank" rel="noopener noreferrer" title="Opens the sender's own unsubscribe page; nothing happens until you confirm there">Unsubscribe &#8599;</a>{% elif row.has_unsubscribe %}<span class="pill unsub">email only</span>{% endif %}</td>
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
  <p class="subtitle">{{ model_name }} vs. rule baseline vs. ground-truth labels ({{ n }} senders).
    Model predictions are out-of-fold ({{ n_folds }}-fold stratified CV): each sender is predicted by a model that never saw its label.</p>

  {{ threshold_control | safe }}

  <div class="summary">
    {% for key, name in [('rule', 'Rule (open_rate == 0)'), ('model', 'Model')] %}
    <div class="card">
      <div class="value">{{ '%.2f' % metrics[key].balanced_accuracy }}</div>
      <div class="label">{{ name }}{% if key == 'model' %} (t = {{ '%.2f' % threshold }}){% endif %}: balanced accuracy</div>
      <div class="label">Interested senders left alone: {{ '%.0f' % (metrics[key].recall_interested * 100) }}%</div>
      <div class="label">Uninterested senders flagged: {{ '%.0f' % (metrics[key].recall_uninterested * 100) }}%</div>
    </div>
    {% endfor %}
    <div class="card"><div class="value">{{ n_disagree }}</div><div class="label">Senders where rule and model disagree</div></div>
  </div>
  <p class="stale">Balanced accuracy = mean of the two per-class recalls (0.50 = always guessing one class). Label source: user = hand-labeled, claude = AI-assisted.</p>

  <table>
    <tr>
      <th>Sender</th><th>Msgs</th><th>Open rate</th><th>Send freq</th><th>Recency (days)</th>
      <th>Ground truth</th><th>Label source</th><th>Rule</th><th>Model</th>
    </tr>
    {% for row in rows %}
    <tr class="{{ 'disagree' if row.rule_pred != row.model_pred else '' }}">
      <td>{{ row.sender }}</td>
      <td>{{ row.message_count }}</td>
      <td>{{ '%.2f' % row.open_rate }}</td>
      <td>{{ '%.2f' % row.sending_frequency }}</td>
      <td>{{ '%.1f' % row.recency_days }}</td>
      <td><span class="pill {{ row.label }}">{{ row.label }}</span></td>
      <td><span class="stale">{{ row.label_source }}</span></td>
      <td><span class="pill {{ row.rule_label }}">{{ row.rule_label }}</span></td>
      <td><span class="pill {{ row.model_label }}">{{ row.model_label }}</span></td>
    </tr>
    {% endfor %}
  </table>
</body>
</html>
"""


def build_eval_data():
    # 5 CV fits per call; cache until the feature/label files change.
    return _build_eval_data(os.path.getmtime(FEATURES_PATH), os.path.getmtime(LABELS_PATH))


@lru_cache(maxsize=1)
def _build_eval_data(_features_mtime, _labels_mtime):
    df = load_labeled_data()
    df = df[df["label"].isin(["interested", "uninterested"])].reset_index(drop=True)
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)
    if "label_source" in labels:
        df = df.merge(labels[["sender", "label_source"]], on="sender", how="left")
    else:
        df["label_source"] = "user"
    X = df[LIVE_FEATURE_COLUMNS].fillna(0)
    y = df["y_true"]

    df["rule_pred"] = apply_rule(df)
    df["rule_label"] = df["rule_pred"].map({1: "uninterested", 0: "interested"})
    df["model_proba"] = cross_val_predict(make_live_model(), X, y, cv=make_cv(), method="predict_proba")[:, 1]

    curve = thresholds.operating_curve(y, df["model_proba"])
    rule_point = {
        "recall_interested": recall_score(y, df["rule_pred"], pos_label=0),
        "share_uninterested_flagged": recall_score(y, df["rule_pred"], pos_label=1),
    }
    df = df.sort_values("message_count", ascending=False)
    return df, curve, thresholds.presets(curve), rule_point


def current_threshold():
    """(threshold, preset_id, threshold-context dict) for this request."""
    _, curve, presets, rule_point = build_eval_data()
    value = request.args.get("threshold") if request.args.get("preset") in (None, "", "custom") \
        else request.args.get("preset")
    t, preset_id = thresholds.resolve(value, presets)
    ctx = dict(threshold=t, preset_id=preset_id, presets=presets,
               point=thresholds.point_at(curve, t), rule_point=rule_point)
    return t, preset_id, ctx


def render_threshold_control(ctx):
    return render_template_string(THRESHOLD_CONTROL, **ctx)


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


def load_live_df(threshold=thresholds.DEFAULT_THRESHOLD):
    if not os.path.exists(LIVE_PATH):
        return None
    df = pd.read_csv(LIVE_PATH)
    # recomputed from model_proba at the chosen threshold rather than read
    df["model_label"] = label_predictions(df, threshold)
    df["known_label"] = df["label"].fillna("unlabeled")
    for col in ("sender_name", "unsubscribe_link"):
        df[col] = df[col].fillna("") if col in df else ""
    if "gmail_link" not in df:
        df["gmail_link"] = df["sender"].map(gmail_search_link)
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
    t, _, tctx = current_threshold()
    df = load_live_df(t)
    if df is None:
        return render_template_string(
            LIVE_TEMPLATE, style=BASE_STYLE, has_data=False, error=error,
            window_days=TRAINING_WINDOW_DAYS, model_name=LIVE_MODEL_NAME,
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
        threshold_control=render_threshold_control(tctx),
        rows=df.to_dict("records"),
        n=len(df),
        n_flagged=n_flagged,
        n_unsub=n_unsub,
        n_insufficient=n_insufficient,
        min_messages=MIN_MESSAGES,
        n_labeled=n_labeled,
        refreshed_at=refreshed_at,
        window_days=TRAINING_WINDOW_DAYS,
        model_name=df["model_name"].iloc[0] if "model_name" in df and len(df) else LIVE_MODEL_NAME,
    )


@app.route("/refresh", methods=["POST"])
def refresh():
    ok, message, _ = do_refresh()
    return redirect(url_for("index", error=None if ok else message))


@app.route("/api/predictions")
def api_predictions():
    """?threshold=<number> or ?preset=<id>; defaults to thresholds.DEFAULT_PRESET.
    The response also carries the presets and the full operating curve, so the
    extension can re-label rows locally when its threshold changes."""
    t, preset_id, tctx = current_threshold()
    _, curve, presets, rule_point = build_eval_data()
    threshold_info = {
        "threshold": t, "preset_id": preset_id, "default_preset": thresholds.DEFAULT_PRESET,
        "presets": presets, "curve": curve.to_dict("records"), "rule_point": rule_point,
        "min_messages": MIN_MESSAGES,
    }
    df = load_live_df(t)
    if df is None:
        return jsonify({"has_data": False, "n": 0, "rows": [], **threshold_info})

    cols = [
        "sender", "sender_name", "message_count", "open_rate", "recency_days",
        "model_proba", "model_label", "has_unsubscribe", "unsubscribe_link",
        "gmail_link", "known_label",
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
        **threshold_info,
    })


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    ok, message, status = do_refresh()
    return jsonify({"status": "ok" if ok else "error", "message": message}), status


@app.route("/evaluation")
def evaluation():
    df, _, _, _ = build_eval_data()
    t, _, tctx = current_threshold()
    df = df.copy()
    df["model_pred"] = (df["model_proba"] > t).astype(int)
    df["model_label"] = df["model_pred"].map({1: "uninterested", 0: "interested"})
    y = df["y_true"]
    metrics = {
        name: {
            "balanced_accuracy": balanced_accuracy_score(y, df[col]),
            "recall_interested": recall_score(y, df[col], pos_label=0),
            "recall_uninterested": recall_score(y, df[col], pos_label=1),
        }
        for name, col in (("rule", "rule_pred"), ("model", "model_pred"))
    }
    return render_template_string(
        EVAL_TEMPLATE,
        style=BASE_STYLE,
        threshold_control=render_threshold_control(tctx),
        threshold=t,
        rows=df.to_dict("records"),
        n=len(df),
        n_folds=make_cv().get_n_splits(),
        metrics=metrics,
        n_disagree=int((df["rule_pred"] != df["model_pred"]).sum()),
        model_name=LIVE_MODEL_NAME,
    )


if __name__ == "__main__":
    app.run(debug=False, port=5050)
