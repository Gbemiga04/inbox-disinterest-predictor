"""Subject-line text features: one 384-d MiniLM sentence embedding per sender.

For each sender, embed its subject lines with all-MiniLM-L6-v2 and average the
vectors. To avoid circularity, the (up to two) subjects that were SHOWN while
the sender was labeled (sender_labels.csv: sample_subjects) are excluded --
otherwise the model could learn from exactly the text the label was based on.
Senders with no remaining subjects (usually 1-2 message senders) get
has_text = 0 and are left out of text experiments.

Embeddings are cached in data/subject_embeddings.npz (gitignored: derived from
inbox content).

    python src/text_features.py
"""

import numpy as np
import pandas as pd

RAW_PATH = "data/raw_messages.csv"
LABELS_PATH = "data/sender_labels.csv"
CACHE_PATH = "data/subject_embeddings.npz"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SUBJECTS_PER_SENDER = 50  # most recent unique subjects; caps cost for very chatty senders


def held_out_subjects(raw: pd.DataFrame, labels: pd.DataFrame) -> dict[str, list[str]]:
    shown = {
        row.sender: {s.strip() for s in str(row.sample_subjects).split(" | ") if s.strip()}
        for row in labels.itertuples()
    }
    out = {}
    raw = raw.dropna(subset=["subject"]).sort_values("timestamp", ascending=False)
    for sender, group in raw.groupby("sender"):
        excluded = shown.get(sender, set())
        subjects = [s for s in dict.fromkeys(group["subject"].str.strip()) if s and s not in excluded]
        out[sender] = subjects[:MAX_SUBJECTS_PER_SENDER]
    return out


def build_embeddings() -> pd.DataFrame:
    from sentence_transformers import SentenceTransformer

    raw = pd.read_csv(RAW_PATH)
    labels = pd.read_csv(LABELS_PATH, keep_default_na=False)
    subjects = held_out_subjects(raw, labels)
    model = SentenceTransformer(MODEL_NAME)

    senders, vectors, counts = [], [], []
    for sender, subs in subjects.items():
        senders.append(sender)
        counts.append(len(subs))
        if subs:
            vectors.append(model.encode(subs, normalize_embeddings=True).mean(axis=0))
        else:
            vectors.append(np.zeros(model.get_sentence_embedding_dimension(), dtype=np.float32))
    np.savez_compressed(CACHE_PATH, senders=np.array(senders), vectors=np.vstack(vectors),
                        counts=np.array(counts))
    return load_embeddings()


def load_embeddings() -> pd.DataFrame:
    data = np.load(CACHE_PATH, allow_pickle=False)
    emb = pd.DataFrame(data["vectors"], columns=[f"emb_{i}" for i in range(data["vectors"].shape[1])])
    emb.insert(0, "sender", data["senders"])
    emb.insert(1, "n_text_subjects", data["counts"])
    emb.insert(2, "has_text", (data["counts"] > 0).astype(int))
    return emb


if __name__ == "__main__":
    emb = build_embeddings()
    print(f"Embedded {len(emb)} senders; {int(emb.has_text.sum())} have held-out subjects "
          f"(median {int(emb.loc[emb.has_text == 1, 'n_text_subjects'].median())} subjects each).")
    print(f"Saved to {CACHE_PATH}")
