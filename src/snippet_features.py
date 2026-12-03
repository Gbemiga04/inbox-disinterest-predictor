"""Body-snippet text features: one 384-d MiniLM embedding per sender, built
from Gmail's ~200-character body previews (data/snippets.csv, see
backfill_snippets.py).

Why snippets as well as subjects: I labeled each sender from two subject lines
and never saw any email bodies, so body text is much less circular than
subject text (text_features.py has to drop the shown subjects and loses ~half
the senders). Every message has a snippet, so nearly every sender gets text.

Per sender: take the most recent unique non-empty snippets (templates repeat,
so duplicates are dropped), embed each with all-MiniLM-L6-v2 (normalized),
and average. Embeddings are cached per unique snippet text in
data/snippet_embeddings.npz (gitignored: derived from inbox content), so any
subset of messages -- e.g. only pre-cutoff mail for the new-sender test -- can
be aggregated without re-encoding.

`exclude_shown=True` additionally drops the snippets of the messages whose
subjects were shown during labeling: a stricter robustness check, in case a
snippet repeats its subject line.

    python src/snippet_features.py      # builds / extends the embedding cache
"""

import os

import numpy as np
import pandas as pd

RAW_PATH = "data/raw_messages.csv"
SNIPPETS_PATH = "data/snippets.csv"
LABELS_PATH = "data/sender_labels.csv"
CACHE_PATH = "data/snippet_embeddings.npz"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
MAX_SNIPPETS_PER_SENDER = 50
SNIP_COLUMNS = [f"snip_{i}" for i in range(DIM)]


def load_messages(raw_path: str = RAW_PATH) -> pd.DataFrame:
    """Training-snapshot messages with their snippets attached."""
    raw = pd.read_csv(raw_path, dtype={"message_id": str})
    if "snippet" in raw:
        raw = raw.drop(columns="snippet")
    snippets = pd.read_csv(SNIPPETS_PATH, dtype={"message_id": str}, keep_default_na=False)
    raw = raw.merge(snippets, on="message_id", how="left")
    raw["snippet"] = raw["snippet"].fillna("").astype(str).str.strip()
    return raw


def shown_subjects(labels: pd.DataFrame) -> dict[str, set[str]]:
    return {row.sender: {s.strip() for s in str(row.sample_subjects).split(" | ") if s.strip()}
            for row in labels.itertuples()}


def sender_snippets(messages: pd.DataFrame, exclude_shown: bool = False,
                    labels: pd.DataFrame | None = None) -> dict[str, list[str]]:
    shown = shown_subjects(labels) if exclude_shown and labels is not None else {}
    msgs = messages[messages["snippet"] != ""].sort_values("timestamp", ascending=False)
    out = {}
    for sender, group in msgs.groupby("sender"):
        if exclude_shown:
            group = group[~group["subject"].fillna("").str.strip().isin(shown.get(sender, set()))]
        out[sender] = list(dict.fromkeys(group["snippet"]))[:MAX_SNIPPETS_PER_SENDER]
    return out


# ------------------------------------------------------------ embedding cache
def _load_cache() -> dict[str, np.ndarray]:
    if not os.path.exists(CACHE_PATH):
        return {}
    data = np.load(CACHE_PATH, allow_pickle=False)
    return dict(zip(data["texts"].tolist(), data["vectors"]))


def embed_texts(texts: list[str]) -> dict[str, np.ndarray]:
    """Vectors for every text, encoding only the ones not cached yet."""
    cache = _load_cache()
    new = [t for t in dict.fromkeys(texts) if t not in cache]
    if new:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME)
        vectors = model.encode(new, normalize_embeddings=True, batch_size=64, show_progress_bar=len(new) > 500)
        cache.update(zip(new, vectors))
        keys = list(cache)
        np.savez_compressed(CACHE_PATH, texts=np.array(keys), vectors=np.vstack([cache[k] for k in keys]))
    return cache


def sender_embeddings(messages: pd.DataFrame, exclude_shown: bool = False,
                      labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """sender, n_snippets, has_snippet, snip_0..snip_383 (zeros when no snippet)."""
    per_sender = sender_snippets(messages, exclude_shown, labels)
    vectors = embed_texts([t for texts in per_sender.values() for t in texts])
    senders = sorted(set(messages["sender"].dropna()))
    mat = np.zeros((len(senders), DIM), dtype=np.float32)
    counts = np.zeros(len(senders), dtype=int)
    for i, s in enumerate(senders):
        texts = per_sender.get(s, [])
        counts[i] = len(texts)
        if texts:
            mat[i] = np.mean([vectors[t] for t in texts], axis=0)
    out = pd.DataFrame(mat, columns=SNIP_COLUMNS)
    out.insert(0, "sender", senders)
    out.insert(1, "n_snippets", counts)
    out.insert(2, "has_snippet", (counts > 0).astype(int))
    return out


if __name__ == "__main__":
    msgs = load_messages()
    emb = sender_embeddings(msgs)
    with_text = emb[emb.has_snippet == 1]
    print(f"{(msgs.snippet != '').sum()} of {len(msgs)} messages have a snippet; "
          f"{len(with_text)} of {len(emb)} senders have text "
          f"(median {int(with_text.n_snippets.median())} unique snippets each).")
    print(f"Embedding cache: {CACHE_PATH}")
