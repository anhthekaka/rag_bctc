"""Scan PDFs, read metadata from the FILE NAME, write manifest.jsonl.
File names: TICKER_YEAR_REPORTTYPE_CONDITION.pdf, e.g. VTJ_2025_BCTCHN_da kiem toan.pdf
(report types seen in the corpus: BCTCHN, Hopnhat, Riengle, BCTC)."""
import hashlib
import json
import re
from pathlib import Path

from src.schemas import Document
from src.text_utils import report_scope, strip_accents

NAME_RE = re.compile(r"^(?P<ticker>[A-Za-z0-9]{2,6})_(?P<year>\d{4})_(?P<rtype>[A-Za-z0-9]+)_(?P<cond>.+)$")


def slugify(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", strip_accents(s)).strip("-")


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_document(pdf_path) -> Document:
    pdf_path = Path(pdf_path)
    sha = sha256_of(pdf_path)
    m = NAME_RE.match(pdf_path.stem)
    if m:
        ticker, year = m["ticker"].upper(), int(m["year"])
        return Document(
            doc_id=f"{ticker}_{year}_{slugify(m['rtype'])}_{slugify(m['cond'])}", ticker=ticker, fiscal_year=year,
            report_type=m["rtype"], scope=report_scope(m["rtype"]), condition=m["cond"],
            file_path=str(pdf_path), sha256=sha)
    return Document(doc_id=f"{slugify(pdf_path.stem)[:60]}_{sha[:8]}", file_path=str(pdf_path), sha256=sha, name_ok=False)


def scan_raw(raw_dir) -> list[Document]:
    """Recursive scan (raw/2021 .. raw/2025 are fine). Duplicate doc_ids are an error."""
    docs = [make_document(p) for p in sorted(Path(raw_dir).rglob("*.pdf"))]
    ids = [d.doc_id for d in docs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate doc_id (check file names): {sorted(dup)}")
    return docs


def write_manifest(docs, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(d.model_dump_json() + "\n")


def read_manifest(path) -> list[Document]:
    p = Path(path)
    if not p.exists():
        return []
    return [Document.model_validate_json(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
