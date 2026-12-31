"""Document metadata. Ticker, year, report type and scope come from the FILE NAME (never from the LLM).
The LLM reads the first pages for the rest. A reviewed file in paths.metadata/<doc_id>.json always wins."""
import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from src.llm import loads_json
from src.schemas import DocMetadata, Document
from src.text_utils import load_companies  # noqa: F401  (re-exported for callers)

SYSTEM = """You extract metadata from the first pages of a Vietnamese financial statement (Markdown).
Rules: use only what the text says; return null when it is not there; never guess.
Return JSON with keys: keywords (max 5), summary (2-3 sentences, Vietnamese), period_end_date (YYYY-MM-DD),
currency_unit (e.g. "VND", "triệu đồng"), auditor, audit_opinion, company_name_in_doc (as printed)."""


class _LLMFields(BaseModel):
    keywords: list[str] = Field(default_factory=list, max_length=5)
    summary: str = ""
    period_end_date: Optional[str] = None
    currency_unit: Optional[str] = None
    auditor: Optional[str] = None
    audit_opinion: Optional[str] = None
    company_name_in_doc: Optional[str] = None


def build_title(d: Document) -> str:
    return f"{d.report_type or 'BCTC'} – {d.fiscal_year or '?'} ({d.ticker or d.doc_id})"


def extract_metadata(markdown: str, document: Document, metadata_dir=None, llm=None,
                     companies: Optional[dict] = None, prefix_chars: int = 12000) -> DocMetadata:
    if metadata_dir:
        reviewed = Path(metadata_dir) / f"{document.doc_id}.json"
        if reviewed.exists():
            return DocMetadata.model_validate_json(reviewed.read_text(encoding="utf-8"))
    company = (companies or {}).get((document.ticker or "").upper(), {})
    base = dict(title=build_title(document), scope=document.scope, company_name=company.get("company_name") or None)
    if llm is None:
        return DocMetadata(summary=" ".join(markdown.split())[:300], **base)
    out = llm([{"role": "system", "content": SYSTEM}, {"role": "user", "content": markdown[:prefix_chars]}])
    return DocMetadata(**base, **_LLMFields.model_validate(loads_json(out["content"])).model_dump())


def check_against_manifest(meta: DocMetadata, document: Document) -> list[str]:
    """Cross-check what the LLM read against the file name. Any warning means: look at that file by hand."""
    warns = []
    if meta.period_end_date and document.fiscal_year and not meta.period_end_date.startswith(str(document.fiscal_year)):
        warns.append(f"period_end_date {meta.period_end_date} does not match fiscal_year {document.fiscal_year} "
                     f"(fine only if the fiscal year is not the calendar year)")
    if document.scope == "unknown":
        warns.append("scope (consolidated/separate) is not in the file name: read the cover page")
    return warns


def save_for_review(meta: DocMetadata, document: Document, metadata_dir) -> Path:
    p = Path(metadata_dir) / f"{document.doc_id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(json.dumps(meta.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    return p
