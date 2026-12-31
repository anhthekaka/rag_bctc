"""BM25 over the same chunks. The corpus is tokenized once at index time (Index.tokens)."""
from rank_bm25 import BM25Okapi

from src.text_utils import segment


class BM25:
    def __init__(self, index):
        self.index = index
        docs = [(index.tokens.get(i) or " ".join(segment(index.chunks[i].text))).split() for i in index.ids]
        self.bm25 = BM25Okapi(docs)

    def search(self, query, allowed, k):
        """Return [(chunk_id, score)] best first. IDF stays corpus-wide under a filter, on purpose."""
        scores = self.bm25.get_scores(segment(query))
        ids = self.index.ids
        order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))     # ties: stable by id
        out = []
        for i in order:
            if scores[i] == 0:
                break
            if allowed is not None and self.index.chunks[ids[i]].report_id not in allowed:
                continue
            out.append((ids[i], float(scores[i])))
            if len(out) == k:
                break
        return out
