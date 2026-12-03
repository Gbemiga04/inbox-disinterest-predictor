"""One-time backfill of Gmail body snippets for messages pulled before
pull_messages.py started saving them.

Covers every message in the training snapshot (data/raw_messages.csv) and the
live message cache (data/message_cache.csv). Snippets go to data/snippets.csv
(message_id, snippet) -- gitignored with the rest of data/*.csv. Uses
format="minimal" (no headers or body payload, just id/labels/snippet), one
request at a time like fetch_metadata. Resumable: progress is saved every
SAVE_EVERY messages, and re-running only fetches what's missing. At the end the
live cache's `snippet` column is filled in too.

    python src/backfill_snippets.py        # ~13 min for ~4,300 messages
"""

import os

import pandas as pd
from googleapiclient.errors import HttpError

from pull_messages import clean_snippet, gmail_service

RAW_PATH = "data/raw_messages.csv"
CACHE_PATH = "data/message_cache.csv"
SNIPPETS_PATH = "data/snippets.csv"
SAVE_EVERY = 200


def load_snippets() -> pd.DataFrame:
    if os.path.exists(SNIPPETS_PATH):
        return pd.read_csv(SNIPPETS_PATH, dtype={"message_id": str}, keep_default_na=False)
    return pd.DataFrame(columns=["message_id", "snippet"])


def wanted_ids() -> list[str]:
    ids: list[str] = []
    for path in (RAW_PATH, CACHE_PATH):
        if os.path.exists(path):
            ids.extend(pd.read_csv(path, dtype={"message_id": str}, usecols=["message_id"])["message_id"])
    return list(dict.fromkeys(ids))


def backfill() -> pd.DataFrame:
    done = load_snippets()
    have = set(done["message_id"])
    todo = [i for i in wanted_ids() if i not in have]
    print(f"{len(have)} snippets already saved; fetching {len(todo)}.", flush=True)

    service = gmail_service()
    rows, missing = [], 0
    for n, msg_id in enumerate(todo, start=1):
        try:
            msg = service.users().messages().get(userId="me", id=msg_id, format="minimal").execute(num_retries=5)
            rows.append({"message_id": msg_id, "snippet": clean_snippet(msg.get("snippet", ""))})
        except HttpError as e:
            if e.resp.status == 404:  # deleted since the pull
                missing += 1
                rows.append({"message_id": msg_id, "snippet": ""})
            else:
                raise
        if n % SAVE_EVERY == 0 or n == len(todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(SNIPPETS_PATH, index=False)
            rows = []
            print(f"  {n}/{len(todo)} fetched", flush=True)
    if missing:
        print(f"{missing} messages no longer exist in Gmail (saved with an empty snippet).")
    return done


def fill_cache(snippets: pd.DataFrame) -> None:
    if not os.path.exists(CACHE_PATH):
        return
    cache = pd.read_csv(CACHE_PATH, dtype={"message_id": str})
    lookup = snippets.set_index("message_id")["snippet"]
    existing = cache["snippet"] if "snippet" in cache else pd.Series("", index=cache.index)
    cache["snippet"] = existing.where(existing.fillna("") != "", cache["message_id"].map(lookup)).fillna("")
    cache.to_csv(CACHE_PATH, index=False)
    print(f"Filled snippets into {CACHE_PATH}.")


if __name__ == "__main__":
    snippets = backfill()
    fill_cache(snippets)
    nonempty = (snippets["snippet"] != "").sum()
    print(f"{len(snippets)} messages, {nonempty} with a non-empty snippet. Saved to {SNIPPETS_PATH}")
