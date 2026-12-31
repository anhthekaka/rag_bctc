"""One LanceDB table per chunker: chunks_fixed / chunks_section / chunks_table.
Each row = a Chunk + its vector + its BM25 tokens (segmented once, at build time, not on every command)."""
import lancedb

from src.chunking.chunk import CHUNKERS, chunk_report
from src.schemas import Chunk
from src.text_utils import segment


def build_indexes(reports, cfg, embed, count, chunkers=CHUNKERS, log=print):
    db = lancedb.connect(cfg["paths"]["index"])
    sizes = {}
    for name in chunkers:
        chunks = [c for r in reports for c in
                  chunk_report(r, name, count, cfg["chunk_tokens"], cfg.get("overlap_tokens", 0),
                               cfg.get("table_context_header", False))]
        if not chunks:
            raise ValueError(f"chunker {name!r} produced no chunks")
        log(f"{name}: {len(chunks)} chunks, embedding ...")
        vectors = embed([c.text for c in chunks])
        rows = [{**c.model_dump(), "vector": v, "tokens": " ".join(segment(c.text))} for c, v in zip(chunks, vectors)]
        db.create_table(f"chunks_{name}", data=rows, mode="overwrite")
        sizes[name] = len(rows)
    return sizes


class Index:
    def __init__(self, index_dir, chunker):
        self.chunker = chunker
        self.table = lancedb.connect(index_dir).open_table(f"chunks_{chunker}")
        rows = self.table.to_arrow().drop_columns(["vector"]).to_pylist()
        self.tokens = {r["id"]: (r.pop("tokens", None) or "") for r in rows}
        self.chunks = {r["id"]: Chunk(**{k: r[k] for k in Chunk.model_fields}) for r in rows}
        self.ids = [r["id"] for r in rows]
        self.reports = {r["report_id"]: (r["ticker"], r["year"]) for r in rows}
