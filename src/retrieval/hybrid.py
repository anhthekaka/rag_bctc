"""Run specs, report filter, dense/BM25/hybrid (RRF) retrieval, query splitting and budgeted context packing."""
from dataclasses import dataclass
from itertools import product, zip_longest

from src.retrieval.dense import dense_search
from src.retrieval.sparse import BM25
from src.schemas import Hit


@dataclass(frozen=True)
class RunSpec:
    chunker: str
    retriever: str          # dense | bm25 | hybrid
    filter: bool = False
    split: bool = False
    frl: bool = False       # M3: route calculation questions through the Financial Reasoning Layer


def rrf(rankings, k=60):
    """Reciprocal rank fusion over lists of ids. Returns [(id, rrf_score)] best first."""
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def select_reports(reports, tickers, years):
    """Report ids allowed by the filter; None means no restriction.
    A missing (ticker, Y) report falls back to Y+1, which holds Y as the comparative column."""
    if not tickers and not years:
        return None
    pool = {i: v for i, v in reports.items() if not tickers or v[0] in tickers}
    if not years:
        return set(pool)
    allowed = set()
    for ticker, year in product(tickers or sorted({t for t, _ in pool.values()}), years):
        for y in (year, year + 1):
            hit = {i for i, v in pool.items() if v == (ticker, y)}
            if hit:
                allowed |= hit
                break
    return allowed


class Retriever:
    def __init__(self, index, parser, embed, candidates=50, rrf_k=60):
        self.index, self.parser, self.embed = index, parser, embed
        self.candidates, self.rrf_k = candidates, rrf_k
        self._bm25 = None
        self._qvec = {}

    def _vector(self, query):
        if query not in self._qvec:
            self._qvec[query] = self.embed([query])[0]
        return self._qvec[query]

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25(self.index)
        return self._bm25

    def _one(self, query, spec, allowed):
        """[(chunk_id, score)] for one query. Score: cosine distance (dense), BM25 score, or RRF score."""
        if allowed is not None and not allowed:
            return []
        dense = bm25 = None
        if spec.retriever in ("dense", "hybrid"):
            dense = dense_search(self.index, self._vector(query), allowed, self.candidates)
        if spec.retriever in ("bm25", "hybrid"):
            bm25 = self.bm25.search(query, allowed, self.candidates)
        if dense is None and bm25 is None:
            raise ValueError(f"unknown retriever: {spec.retriever}")
        if dense is not None and bm25 is not None:
            return rrf([[i for i, _ in dense], [i for i, _ in bm25]], self.rrf_k)
        return dense if dense is not None else bm25

    def search(self, question, spec, tickers=None, years=None):
        """Ranked Hits plus what was parsed. Explicit tickers/years (the FRL asks for exact reports) skip the parser."""
        explicit = tickers is not None or years is not None
        if explicit:
            tickers, years = list(tickers or []), list(years or [])
        elif spec.filter or spec.split:
            tickers, years = self.parser.parse(question)
        else:
            tickers, years = [], []
        pairs = list(product(tickers or [None], years or [None]))
        if spec.split and len(pairs) > 1:
            rankings = []
            for ticker, year in pairs:
                suffix = ", ".join(x for x in (ticker, f"năm {year}" if year else None) if x)
                query = f"{self.parser.strip_years(question)} ({suffix})"
                allowed = select_reports(self.index.reports, [ticker] if ticker else [],
                                         [year] if year else []) if spec.filter else None
                rankings.append(self._one(query, spec, allowed))
            # Round-robin so every (ticker, year) gets a share of the same budget.
            scored = {}
            for row in zip_longest(*rankings):
                for item in row:
                    if item:
                        scored.setdefault(item[0], item[1])
            ranked = list(scored.items())
        else:
            allowed = select_reports(self.index.reports, tickers, years) if spec.filter else None
            ranked = self._one(question, spec, allowed)
        hits = [Hit(chunk=self.index.chunks[i], rank=r, score=s, source=spec.retriever)
                for r, (i, s) in enumerate(ranked, 1)]
        return hits, {"tickers": tickers, "years": years}


def source_header(label, chunk):
    pages = ", ".join(map(str, chunk.pages))
    return f"[{label}] {chunk.ticker} | báo cáo năm {chunk.year} | trang PDF {pages}"


def pack_context(hits, count, budget):
    """Fill the evidence budget in rank order; headers count toward it. Returns (chunks, tokens_used)."""
    picked, used = [], 0
    for h in hits:
        n = count(source_header(f"S{len(picked) + 1}", h.chunk)) + count(h.chunk.text)
        if used + n <= budget:
            picked.append(h.chunk)
            used += n
    return picked, used
