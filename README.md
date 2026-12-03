# Inbox Disinterest Predictor

Predicting sender disinterest for automated inbox decluttering — a senior seminar project.

## Goal

Most inbox tools flag "dead" senders with a fixed rule (e.g. "unopened in the last N
emails"). This project asks whether a model trained on one user's own engagement
history can identify "Likely Uninterested" senders more accurately than a generic
rule for that same user, and surfaces the result in a dashboard.

## Research questions

1. Does a personalized trained model significantly outperform a simple threshold rule
   ("never opened") at classifying "Likely Uninterested" senders for a given user?
2. Which signals contribute most to that prediction?

## Result (final, Dec 2026)

On the 198 senders labeled by the inbox owner (72 interested), the live model
(Logistic Regression on behavioral + Gmail-metadata features) reaches 0.78
balanced accuracy vs. 0.70 for the rule, a +0.09 gain (paired-bootstrap 95% CI
[+0.03, +0.15]), mostly by not flagging senders the owner cares about. The
strongest single signal is body-snippet text (MiniLM sentence embeddings of
Gmail's ~200-character body preview). Aggregate results are in `reports/final/`.

## Scope

- Trained and evaluated on a single Gmail inbox: a personalization study, not a
  general-purpose spam classifier.
- Features: behavioral (open rate, sending frequency, recency), Gmail metadata
  (tab shares, Important, List-Unsubscribe, no-reply/freemail, domain size), and
  body-snippet text embeddings (computed locally; no email text leaves the machine).
- Ground-truth labels are assigned per sender from the address and two sample
  subjects, never from open rate, to avoid circularity against the rule baseline.
  Criterion: "interested" = would want to keep receiving it and would notice if it
  stopped.

## Pipeline

| Step | Script |
|---|---|
| Gmail OAuth (read-only) | `src/gmail_auth.py` |
| Pull messages (sender, subject, read state, labels, unsubscribe header, snippet) | `src/pull_messages.py`, `src/backfill_snippets.py` |
| Per-sender features | `src/aggregate_features.py` |
| Labeling sheets, blind re-label checks, user label rounds | `src/build_labeling_sheet.py`, `src/label_consistency.py`, `src/user_label_round.py` |
| Text features (subjects / body snippets) | `src/text_features.py`, `src/snippet_features.py` |
| Live model definition | `src/model_config.py` |
| Evaluation: paired tests, new-sender test, operating curve | `src/week10_analysis.py` |
| Snippet experiments / grouped signal importance (RQ2) | `src/snippet_analysis.py`, `src/signal_importance.py` |
| Dashboard + API (threshold control, live Gmail refresh) | `src/dashboard.py`, `src/live_predict.py`, `src/thresholds.py` |
| Chrome extension | `extension/` (load unpacked; needs the dashboard running on port 5050) |

Run everything from the repo root, e.g. `python src/dashboard.py`.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Place a Gmail API OAuth `credentials.json` (Desktop app type, `gmail.readonly` scope)
in the project root — this file is gitignored and must be created per-machine via the
Google Cloud Console.
