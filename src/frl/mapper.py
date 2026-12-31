"""Fetch the inputs of a formula through the M2 retriever and read them from the retrieved table rows.

Rules that keep the numbers honest:
  * Regex first (exact digits as printed), LLM only if the regex finds nothing, and the LLM's number must
    literally occur in the evidence ("grounded"), otherwise it is rejected.
  * Only the last TWO numeric cells of a row are values (this year, previous year). Note-reference cells
    ("5.5.1") are never values. A dash is an explicit zero.
  * Column: the report of year Y gives the first value column; the report of year Y+1 gives its comparative column.
  * IS and CF share 2-digit codes (20 = gross profit / operating cash flow), so the statement title in the chunk
    must match the formula's statement; BS has unique 3-digit codes."""
import re
from typing import Any, Callable, Dict, List, Optional

from src.frl.calculator import load_formulas, parse_vn_number
from src.frl.prompts import format_extraction_prompt
from src.llm import loads_json
from src.text_utils import detect_statement, is_table_row

# retriever(query: str, ticker: str, year: int, top_k: int = 5) -> list[dict]; dicts need text, ticker, year, pages
RetrieverFn = Callable[..., List[Dict[str, Any]]]
LLMJsonFn = Callable[[str], str]

STATEMENT_OF = {"B01-DN": "BS", "B02-DN": "IS", "B03-DN": "CF"}
NUM_CELL = re.compile(r"^\(?-?\d{1,3}(?:\.\d{3})+\)?$")      # 1.234.567 / (1.234)
PLAIN_CELL = re.compile(r"^\(?-?\d{4,}\)?$")                  # the dots were lost in OCR
DASH = {"-", "–", "—"}


def _pages(chunk) -> str:
    return ", ".join(map(str, chunk.get("pages") or [])) or "?"


def _source(chunk, via_comparative=False) -> str:
    tail = " (cột so sánh)" if via_comparative else ""
    return f"{chunk['ticker']} | năm {chunk['year']} | trang {_pages(chunk)}{tail}"


def detect_unit(text: str) -> str:
    """Unit of the figures: the 'Đơn vị tính' line first, then unit words in the header, longest first."""
    m = re.search(r"đơn vị(?: tính)?\s*:?\s*([^\n|]+)", text, re.I)
    if m:
        return m.group(1).strip().rstrip(".")
    low = text.lower()
    for unit in ("tỷ đồng", "triệu đồng", "nghìn đồng", "ngàn đồng"):
        if unit in low:
            return unit
    return "VND" if re.search(r"\bvn[dđ]\b", low) else ""


def _value_cells(line: str, code: str):
    """[cur, prev] floats from a markdown table row whose cell equals `code`, else None."""
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if code not in cells:
        return None
    vals = []
    for c in cells[cells.index(code) + 1:]:
        if c in DASH:
            vals.append(0.0)
        elif NUM_CELL.match(c) or PLAIN_CELL.match(c):
            vals.append(parse_vn_number(c))
    return vals[-2:] if len(vals) >= 2 else None             # one number is ambiguous: refuse


def _extract_with_regex(chunks, code, statement, target_year):
    if not code:
        return None
    for ch in chunks:
        text = ch.get("text", "")
        col = 0 if ch["year"] == target_year else 1 if ch["year"] == target_year + 1 else None
        if col is None:
            continue
        found = detect_statement(text)
        if statement and found and found != statement:
            continue                                          # same code, another statement
        if statement in ("IS", "CF") and not found:
            continue                                          # 2-digit codes are ambiguous without a title
        for line in text.splitlines():
            if not is_table_row(line):
                continue
            vals = _value_cells(line, code)
            if vals is not None and vals[col] is not None:
                return {"value": vals[col], "unit": detect_unit(text), "source": _source(ch, col == 1)}
    return None


def _grounded(value, chunks) -> bool:
    """The number must occur as digits in the evidence: an LLM may copy a number, never invent one."""
    want = str(int(abs(value)))
    for ch in chunks:
        for tok in re.findall(r"\d[\d.,]*\d|\d", ch.get("text", "")):
            if re.sub(r"\D", "", tok).lstrip("0") == want:
                return True
    return False


def _extract_with_llm(llm_call, chunks, label, code, ticker, target_year):
    ctx = "\n\n".join(f"[S{i}] ({_source(ch)}; báo cáo năm {ch['year']})\n{ch.get('text', '')}"
                      for i, ch in enumerate(chunks, 1))
    try:
        data = loads_json(llm_call(format_extraction_prompt(label, code, ticker, target_year, ctx)))
        value = parse_vn_number(data.get("value"))
    except (ValueError, TypeError, AttributeError):
        return None
    if value is None or not _grounded(value, chunks):
        return None
    ch = chunks[0]
    return {"value": value, "unit": (data.get("unit") or "").strip() or detect_unit(ch.get("text", "")),
            "source": f"{ticker} | năm {target_year} | trang {data.get('page', _pages(ch))} (LLM)"}


def fetch_variables_from_rag(rag_retriever: RetrieverFn, indicator_id: str, ticker: str, year: int,
                             llm_call: Optional[LLMJsonFn] = None, top_k: int = 5,
                             custom_label: Optional[str] = None, custom_code: Optional[str] = None,
                             custom_report: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Inputs for calculate_indicator(). The retriever must already apply the ticker/year filter, including the
    Y -> Y+1 report fallback; this function reads the right column from whichever report comes back."""
    formulas = load_formulas()
    if indicator_id not in formulas:
        raise KeyError(f"Unknown indicator_id: {indicator_id}")
    out: Dict[str, Dict[str, Any]] = {}
    for req in formulas[indicator_id]["required_vars"]:
        target_year = year if req["period"] == "t" else year - 1
        label = custom_label or req["label"]
        code = custom_code or req.get("code")
        report = custom_report or req.get("report")
        statement = STATEMENT_OF.get(report or "")
        query = f"{label} Mã số {code} {report or ''} {ticker} năm {target_year}".replace("  ", " ")
        chunks = rag_retriever(query=query, ticker=ticker, year=target_year, top_k=top_k)
        if not chunks:
            out[req["var"]] = {"value": None, "unit": "", "source": f"no chunk for {ticker} năm {target_year}"}
            continue
        got = _extract_with_regex(chunks, code, statement, target_year)
        if got is None and llm_call is not None:
            got = _extract_with_llm(llm_call, chunks, label, code, ticker, target_year)
        out[req["var"]] = got or {"value": None, "unit": "",
                                  "source": f"code {code} not found in the retrieved {report or 'chunks'} "
                                            f"({ticker} năm {target_year})"}
    return out
