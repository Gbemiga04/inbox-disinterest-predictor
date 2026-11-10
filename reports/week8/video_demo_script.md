# Progress Report 3: video demo script (about 5 minutes)

The midterm feedback asked for less time on the data and more on the algorithms, the training code and the evaluation. This script is weighted that way.

Before recording, open VS Code on the repo with a terminal (venv active). Also open `reports/week8/` in Explorer.

## 1. Recap (about 30 seconds)
- "At the midterm, the trained models didn't beat the never-opened rule, and 97.8% of my email is unread, so open rate barely helps. This cycle I tried better features and more labels."

## 2. The bigger pull (about 30 seconds)
- Show `src/pull_messages.py`: the new `--query` argument.
- Say: "I pulled everything since Sept 1. That's 4,342 messages from 274 senders. I went by date because the 1,500 most recent would have dropped the senders I'd already labeled."
- Don't re-run it on camera (it takes about 10 minutes). Just show the command:
  `python src/pull_messages.py --count 5000 --query "after:2026/09/01"`

## 3. The new features (about 1 minute)
- Show `src/aggregate_features.py`: `add_message_flags` (Gmail tab shares, Important, unsubscribe) and `sender_type_features`.
- Run `python src/aggregate_features.py` live. It's fast and prints "Aggregated 274 senders."
- Explain that each feature is the share of a sender's emails with that Gmail label, averaged per sender.

## 4. Labels (about 45 seconds)
- Open `data/sender_labels.csv` in Excel and show the `label_round` and `label_source` columns.
- **Don't scroll slowly through the rows.** Sender addresses and subjects are personal; zoom out or show only a few rows.
- Say plainly: "I labeled the first 92. An AI assistant labeled the other 182 using my written criterion, and I accepted them. Each row records who labeled it."

## 5. The training and evaluation code (about 1.5 minutes)
- Show `src/feature_analysis.py`:
  - `FEATURE_SETS`: behavioral vs. metadata vs. combined.
  - `compare_feature_sets`: `RepeatedStratifiedKFold` with 5 folds × 10 repeats; every model is trained only on the training folds and scored on the held-out fold.
  - `permutation_importance` runs on `X_te`, the held-out fold, never on training data.
- Explain why the main metric is balanced accuracy: always guessing "uninterested" already gets about 0.84 F1.
- Run `python src/feature_analysis.py --source user`. It takes about a minute, so you can cut the wait in editing. Point at the printed table.

## 6. Results (about 1 minute)
- Open `fig_feature_set_ablation.png`. On all 274 senders, the metadata model scores 0.76 balanced accuracy vs. 0.68 for the rule, and it leaves alone 74% of the senders I care about vs. 44% for the rule.
- Open `fig_permutation_importance_combined.png`. The Promotions share and the unsubscribe share matter about as much as open rate.
- The honest part: "On only my own 92 labels, there's no gain. Most of the improvement shows up on the AI-labeled senders, so next cycle I'll check how often the AI agrees with me (Cohen's kappa)."

## 7. Next steps (about 20 seconds)
- Agreement check on the AI labels, subject-line embeddings, McNemar's test, new-sender test, and updating the dashboard to the new model.

After recording, paste the link into the "Video Demo" section at the end of `scripts/build_report3.py` and re-run it, or edit the .docx directly and re-export the PDF.
