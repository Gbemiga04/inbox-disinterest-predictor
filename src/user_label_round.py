"""Round 3 of my own labels (Report 4 next step: "label more senders myself,
focusing on likely-interested ones, to narrow the confidence intervals").

Only 18 of my 92 hand labels are "interested", so every result on my own labels
has wide intervals. This round re-labels AI-labeled senders myself, enriched
for likely-interested ones:
  - every sender the AI labeled "interested", plus
  - a random N_UNINTERESTED of the AI's "uninterested" senders, mixed in so the
    sheet isn't all one class (otherwise I'd know what answer is "expected").
Senders already on the blind re-labeling sheet (label_consistency.py) are
skipped. The sheet is shuffled and shows no labels -- only the sender and the
same two sample subjects shown in earlier rounds, so text_features.py keeps
excluding exactly the subjects the label was based on.

The selection uses the AI's labels, not the live model's output, so the model
being evaluated had no say in which senders I label.

    python src/user_label_round.py sample   # writes data/user_label_round3_sheet.csv
    (fill in interested / uninterested without opening sender_labels.csv)
    python src/user_label_round.py apply    # my labels replace the AI's
    python src/week10_analysis.py           # re-run the main comparison

Labeling criterion (same as every round): a sender is "interested" if I would
want to keep receiving its email and would notice if it stopped; otherwise
"uninterested".

Note for the write-up: AI agreement measured on this round is on a sample
enriched for AI-"interested" senders, so it is not a random-sample kappa --
the blind sheet's ai_agreement kappa is the unbiased one.
"""

import argparse
import json
import os
from datetime import datetime

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from label_consistency import KEY_PATH as BLIND_KEY_PATH
from label_consistency import ORDER, VALID, apply_user_labels, load_labeled

SHEET_PATH = "data/user_label_round3_sheet.csv"
KEY_PATH = "data/user_label_round3_key.csv"
RESULT_PATH = "reports/final/round3_ai_agreement.json"
N_UNINTERESTED = 20
RANDOM_STATE = 7


def sample() -> None:
    if os.path.exists(SHEET_PATH):
        raise SystemExit(f"{SHEET_PATH} already exists; delete it (and the key) to redraw.")
    labeled = load_labeled()
    ai = labeled[labeled["label_source"] == "claude"]
    if os.path.exists(BLIND_KEY_PATH):
        ai = ai[~ai["sender"].isin(pd.read_csv(BLIND_KEY_PATH)["sender"])]

    interested = ai[ai["label"] == "interested"]
    uninterested = ai[ai["label"] == "uninterested"]
    picked = pd.concat([
        interested,
        uninterested.sample(n=min(N_UNINTERESTED, len(uninterested)), random_state=RANDOM_STATE),
    ]).sample(frac=1, random_state=RANDOM_STATE)

    sheet = picked[["sender", "sample_subjects"]].copy()
    sheet["label"] = ""
    sheet.to_csv(SHEET_PATH, index=False)
    key = picked[["sender", "label"]].rename(columns={"label": "ai_label"})
    key["sampled_on"] = f"{datetime.now():%Y-%m-%d}"
    key.to_csv(KEY_PATH, index=False)
    print(f"Wrote {len(sheet)} senders to {SHEET_PATH} "
          f"({len(interested)} AI-interested + {len(sheet) - len(interested)} AI-uninterested, shuffled).")
    print("Label them with: interested / uninterested -- without opening sender_labels.csv.")


def apply() -> None:
    sheet = pd.read_csv(SHEET_PATH, keep_default_na=False)
    sheet["new_label"] = sheet["label"].str.strip().str.lower()
    done = sheet[sheet["new_label"].isin(VALID)]
    if done.empty:
        raise SystemExit("No labels in the sheet yet.")
    if len(done) < len(sheet):
        print(f"Note: {len(sheet) - len(done)} of {len(sheet)} rows are still blank; applying the {len(done)} done.")

    key = pd.read_csv(KEY_PATH, keep_default_na=False)
    merged = key.merge(done[["sender", "new_label"]], on="sender")
    result = {
        "n": int(len(merged)),
        "raw_agreement": float((merged["ai_label"] == merged["new_label"]).mean()),
        "cohens_kappa": float(cohen_kappa_score(merged["ai_label"], merged["new_label"], labels=ORDER)),
        "n_new_interested": int((merged["new_label"] == "interested").sum()),
        "note": "Sample enriched for AI-'interested' senders; not a random-sample kappa.",
    }
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Agreement with the AI on this round: {result['raw_agreement']:.1%} "
          f"(kappa {result['cohens_kappa']:.2f}, n={result['n']}); saved to {RESULT_PATH}")

    apply_user_labels(done[["sender", "new_label"]], f"round3_{datetime.now():%Y-%m-%d}")
    print("Next: python src/week10_analysis.py  (re-runs the main comparison on the updated labels)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sample", "apply"])
    {"sample": sample, "apply": apply}[parser.parse_args().step]()
