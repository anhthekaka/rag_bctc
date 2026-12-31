"""Pydantic schemas shared by every stage."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ParseStats(BaseModel):
    n_pages: int = 0
    n_tables: int = 0
    chars: int = 0                       # text characters in the Markdown export (page markers excluded)
    ocr: bool = False
    docling_sha256: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


class Document(BaseModel):
    """One PDF report. doc_id is the file stem slug and equals the Docling JSON file name."""
    doc_id: str
    ticker: Optional[str] = None
    fiscal_year: Optional[int] = None
    report_type: Optional[str] = None            # as written in the file name: BCTCHN, Hopnhat, Riengle, BCTC
    scope: Literal["consolidated", "separate", "unknown"] = "unknown"
    condition: Optional[str] = None
    file_path: str
    sha256: str
    name_ok: bool = True                         # False if the file name does not follow TICKER_YEAR_TYPE_CONDITION
    parse: Optional[ParseStats] = None


class Chunk(BaseModel):
    id: str
    report_id: str
    ticker: str
    year: int
    pages: list[int]
    text: str


class Hit(BaseModel):
    chunk: Chunk
    rank: int                                    # 1-based position in the returned list
    score: Optional[float] = None                # cosine distance (dense), BM25 score, or RRF score
    source: str = ""                             # dense | bm25 | hybrid


class FRLResult(BaseModel):
    status: Literal["ok", "error"]
    indicator_id: str
    name: Optional[str] = None
    result: Optional[float] = None
    unit: Optional[str] = None
    inputs: dict[str, float] = Field(default_factory=dict)
    input_units: dict[str, str] = Field(default_factory=dict)
    trace: list[str] = Field(default_factory=list)
    sources: dict[str, str] = Field(default_factory=dict)
    message: Optional[str] = None
    error_type: Optional[Literal["unknown_indicator", "missing_input", "invalid_value", "unit_mismatch",
                                 "zero_division", "formula_error"]] = None


class DocMetadata(BaseModel):
    title: str
    company_name: Optional[str] = None           # from companies.csv, not from the LLM
    scope: str = "unknown"
    keywords: list[str] = Field(default_factory=list, max_length=5)
    summary: str = ""
    period_end_date: Optional[str] = None        # YYYY-MM-DD
    currency_unit: Optional[str] = None
    auditor: Optional[str] = None
    audit_opinion: Optional[str] = None
    company_name_in_doc: Optional[str] = None
