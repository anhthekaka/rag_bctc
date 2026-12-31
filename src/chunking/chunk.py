"""Chunking: load a frozen Docling JSON into blocks (text and tables, PDF page numbers kept), then cut them
three ways under one token cap:  fixed | section | table  ("table" is also accepted as "table_aware").

  fixed    plain windows over the text, tables included: the naive baseline
  section  never crosses a heading; the heading path starts every chunk
  table    like section, but a table is cut by rows and the header rows repeat in every chunk

Page credit: a chunk lists every PDF page its text came from. A table that Docling merged across pages gives all
its chunks all of those pages (reported as a warning), which can inflate page-level recall."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from docling_core.types.doc import DoclingDocument

from src.schemas import Chunk
from src.text_utils import is_title, upper_ratio

CHUNKERS = ("fixed", "section", "table")
NAME_RE = re.compile(r"^([A-Z0-9]+)_(?:FY)?(\d{4})(?:_|$)")
ROMAN_RE = re.compile(r"^[IVX]+\s*[.\-)]\s+\S")
SKIP_LABELS = {"page_header", "page_footer"}      # repeated on every page: noise for retrieval
NUMBER_RE = re.compile(r"\d[\d.,]{3,}")


# ---------------------------------------------------------------- 1. Docling JSON -> blocks
@dataclass
class Block:
    kind: str                      # "text" | "table"
    text: str
    pages: list
    section: tuple = ()            # heading path
    header_rows: list = field(default_factory=list)   # tables only, markdown lines
    body_rows: list = field(default_factory=list)


@dataclass
class Report:
    report_id: str
    ticker: str
    year: int
    blocks: list
    warnings: list = field(default_factory=list)


def _row(cells):
    return "| " + " | ".join(re.sub(r"\s+", " ", c.text).strip() for c in cells) + " |"


def _level(text, labelled):
    if is_title(text) and (labelled or upper_ratio(text) >= 0.6):
        return 1
    if not labelled:
        return None
    return 2 if ROMAN_RE.match(text) else 3


def _header_count(grid):
    """Rows flagged as column headers. If Docling flagged none, the first row counts as a header only when it
    holds no number (otherwise a data row would be repeated in every chunk of the table)."""
    n = 0
    for row in grid:
        if any(c.column_header for c in row):
            n += 1
        else:
            break
    if n:
        return n
    first = " ".join(c.text for c in grid[0])
    return 0 if NUMBER_RE.search(first) else 1


def load_report(path):
    path = Path(path)
    m = NAME_RE.match(path.stem)
    if not m:
        raise ValueError(f"{path.name}: expected TICKER_YEAR_... file name")
    doc = DoclingDocument.load_from_json(path)
    blocks, stack, warnings = [], {}, []
    for item, _ in doc.iterate_items():
        pages = sorted({p.page_no for p in getattr(item, "prov", [])})
        section = tuple(stack[k] for k in sorted(stack))
        raw = getattr(item, "label", "")
        label = getattr(raw, "value", None) or str(raw)
        if label in SKIP_LABELS:
            continue
        if label in ("table", "document_index"):
            grid = getattr(getattr(item, "data", None), "grid", None)
            if not grid:
                continue
            n_head = _header_count(grid)
            head, body = [_row(r) for r in grid[:n_head]], [_row(r) for r in grid[n_head:]]
            if len(pages) > 1:
                warnings.append(f"table spans PDF pages {pages}: its chunks are credited with all these pages")
            blocks.append(Block("table", "\n".join(head + body), pages, section, head, body))
            continue
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        level = _level(text, label in ("section_header", "title")) if len(text) <= 150 else None
        if level:
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = text
            section = tuple(stack[k] for k in sorted(stack))
        blocks.append(Block("text", text, pages, section))
    return Report(path.stem, m.group(1), int(m.group(2)), blocks, warnings)


def load_corpus(docling_dir):
    paths = sorted(Path(docling_dir).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No Docling JSON files in {docling_dir}")
    return [load_report(p) for p in paths]


# ---------------------------------------------------------------- 2. blocks -> chunks
def _pieces(text, pages):
    """Words with their trailing whitespace, so line breaks survive re-joining."""
    return [(p, pages) for p in re.findall(r"\S+\s*", text.rstrip() + "\n")]


def _window(pieces, count, cap, overlap=0):
    """Greedy token windows over (piece, pages) pairs."""
    sizes = [count(p) for p, _ in pieces]
    start = 0
    while start < len(pieces):
        end, total = start, 0
        while end < len(pieces) and (end == start or total + sizes[end] <= cap):
            total += sizes[end]
            end += 1
        part = pieces[start:end]
        yield "".join(p for p, _ in part).strip(), sorted({n for _, ps in part for n in ps})
        if end == len(pieces):
            break
        back, kept = end, 0
        while back - 1 > start and kept + sizes[back - 1] <= overlap:
            back -= 1
            kept += sizes[back]
        start = back


def _pack(units, count, cap, prefix=""):
    """Pack whole (text, pages) units under the cap; split only units that are too big.
    `prefix` (heading path, table header) is repeated on every chunk."""
    room = cap - (count(prefix) if prefix else 0)
    if room < cap // 2:          # prefix too long to repeat
        units, prefix, room = [(prefix, units[0][1])] + units, "", cap
    buf, pages, total = [], set(), 0

    def flush():
        return (prefix + "\n" + "\n".join(buf)).strip(), sorted(pages)

    for text, unit_pages in units:
        n = count(text)
        if buf and total + n > room:
            yield flush()
            buf, pages, total = [], set(), 0
        if n > room:
            for part, part_pages in _window(_pieces(text, unit_pages), count, room):
                yield (prefix + "\n" + part).strip(), part_pages
            continue
        buf.append(text)
        pages.update(unit_pages)
        total += n
    if buf:
        yield flush()


def _sections(blocks):
    group = []
    for b in blocks:
        if group and b.section != group[0].section:
            yield group
            group = []
        group.append(b)
    if group:
        yield group


def _section_chunks(group, count, cap):
    heading = " > ".join(group[0].section)
    units = []
    for b in group:
        if b.text in group[0].section:     # the heading line is already in the prefix
            continue
        rows = b.header_rows + b.body_rows if b.kind == "table" else [b.text]
        units += [(r, b.pages) for r in rows]
    if not units:
        units, heading = [(b.text, b.pages) for b in group], ""
    yield from _pack(units, count, cap, heading)


def _table_chunks(table, unit_line, count, cap, tag=""):
    prefix = "\n".join(
        x for x in (tag, " > ".join(table.section), unit_line, "\n".join(table.header_rows)) if x
    )
    rows = [(r, table.pages) for r in table.body_rows]
    if not rows:
        rows, prefix = [(table.text, table.pages)], "\n".join(x for x in (tag, " > ".join(table.section)) if x)
    yield from _pack(rows, count, cap, prefix)


def chunk_report(report, chunker, count, cap, overlap=0, context_header=False):
    chunker = "table" if chunker == "table_aware" else chunker
    if chunker == "fixed":
        pieces = [x for b in report.blocks for x in _pieces(b.text, b.pages)]
        parts = _window(pieces, count, cap, overlap)
    elif chunker == "section":
        parts = (p for g in _sections(report.blocks) for p in _section_chunks(g, count, cap))
    elif chunker == "table":
        parts = []
        for group in _sections(report.blocks):
            narrative, unit_line = [], ""
            for b in group:
                if b.kind == "table":
                    tag = (f"[{report.ticker} | năm {report.year} | trang {', '.join(map(str, b.pages))}]"
                           if context_header else "")
                    parts += _table_chunks(b, unit_line, count, cap, tag)
                else:
                    narrative.append(b)
                    if re.search(r"đơn vị( tính)?\s*:", b.text, re.I):
                        unit_line = b.text
            # A heading or unit line beside a table is already in the table's prefix.
            has_table = len(narrative) < len(group)
            covered = all(b.text in b.section or b.text == unit_line for b in narrative)
            if narrative and not (has_table and covered):
                parts += _section_chunks(narrative, count, cap)
    else:
        raise ValueError(f"unknown chunker: {chunker}")
    return [
        Chunk(id=f"{report.report_id}:{chunker}:{i:05d}", report_id=report.report_id,
              ticker=report.ticker, year=report.year, pages=pages, text=text)
        for i, (text, pages) in enumerate(parts)
    ]
