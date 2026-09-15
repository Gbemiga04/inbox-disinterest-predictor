# Inbox Disinterest Predictor

Predicting sender disinterest for automated inbox decluttering — a senior seminar project.

## Goal

Most inbox tools flag "dead" senders with a fixed rule (e.g. "unopened in the last N
emails"). This project asks whether a model trained on one user's own engagement
history can identify "Likely Uninterested" senders more accurately than a generic
rule for that same user, and surfaces the result in a dashboard.

## Research questions

1. Does a personalized trained model significantly outperform a simple threshold rule
   at classifying "Likely Uninterested" senders for a given user?
2. Which behavioral signals (open rate, sending frequency, recency, folder actions)
   contribute most to that prediction?

## Scope

- Trained and evaluated on a single Gmail inbox — this is a personalization study,
  not a general-purpose spam classifier.
- Features are behavioral/metadata only (open rate, sending frequency, recency,
  folder). Content-based similarity between messages is explicitly out of scope.
- Ground-truth labels are assigned manually by the inbox owner per sender (not
  derived from open rate), to avoid circularity against the rule-based baseline.

## Pipeline

1. `src/gmail_auth.py` — Gmail API OAuth (read-only scope).
2. `src/pull_messages.py` — pulls historical messages via `Messages.list`/`Messages.get`
   (sender, subject, timestamp, `UNREAD` state, folder), saves to `data/raw_messages.csv`.
3. `src/aggregate_features.py` — aggregates per-sender features (open rate, sending
   frequency, recency) with pandas, saves to `data/sender_features.csv`.
4. `src/build_labeling_sheet.py` — builds `data/sender_labels.csv` (sender, sample
   subjects, message count, recency — no open_rate) for manual ground-truth labeling.
5. *(next)* Rule-based baseline, Logistic Regression / Random Forest models
   (sender-level train/test split), feature ablation.
6. *(next)* Flask dashboard surfacing "Likely Uninterested" senders.

## Status

Data pipeline (auth → pull → feature aggregation → labeling sheet) is working
end to end. `data/sender_labels.csv` is generated and awaiting manual labels
before the baseline/model step can start. See progress report for current results.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Place a Gmail API OAuth `credentials.json` (Desktop app type, `gmail.readonly` scope)
in the project root — this file is gitignored and must be created per-machine via the
Google Cloud Console.
