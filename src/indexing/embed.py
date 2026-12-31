"""BAAI/bge-m3 (normalized embeddings), token counter, and a crash-safe on-disk embedding cache.
bge-m3 needs no query instruction. Models load lazily, so commands that hit the cache never load them."""
import hashlib
import sqlite3
from functools import lru_cache
from pathlib import Path


class BGEEmbedder:
    def __init__(self, model="BAAI/bge-m3", batch_size=8, max_seq_length=1024):
        self.name, self.batch_size, self.max_seq_length = model, batch_size, max_seq_length
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.name)
            self._model.max_seq_length = self.max_seq_length
        return self._model

    def __call__(self, texts):
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 100).tolist()


class CachedEmbedder:
    """Vectors cached in SQLite, keyed by sha256(model + text). A rebuilt index, a second chunker that produces
    the same text, or a run that crashed half way never re-embeds what is already stored."""

    def __init__(self, embed, model_name, path, commit_every=64):
        self.embed, self.model_name, self.commit_every = embed, model_name, commit_every
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
        self.hits = self.misses = 0

    def _key(self, text):
        return hashlib.sha256((self.model_name + "\0" + text).encode("utf-8")).hexdigest()

    def __call__(self, texts):
        import numpy as np
        keys = [self._key(t) for t in texts]
        have = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            marks = ",".join("?" * len(part))
            have.update(self.db.execute(f"SELECT k, v FROM emb WHERE k IN ({marks})", part).fetchall())
        todo = {}
        for k, t in zip(keys, texts):
            if k not in have:
                todo.setdefault(k, t)
        self.hits += len(keys) - len(todo)
        self.misses += len(todo)
        items = list(todo.items())
        for i in range(0, len(items), self.commit_every):
            batch = items[i:i + self.commit_every]
            vecs = self.embed([t for _, t in batch])
            rows = [(k, np.asarray(v, dtype=np.float32).tobytes()) for (k, _), v in zip(batch, vecs)]
            self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)
            self.db.commit()                         # resume point if the process dies
            have.update(rows)
        return [np.frombuffer(have[k], dtype=np.float32).tolist() for k in keys]


def token_counter(model="BAAI/bge-m3"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)

    @lru_cache(maxsize=200_000)
    def count(text):
        return len(tok.encode(text, add_special_tokens=False, verbose=False))

    return count
