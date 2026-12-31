"""Text helpers shared by parsing, chunking and retrieval: NFC, Vietnamese segmentation, aliases, report type."""
import csv
import re
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_TABLE_SEP = re.compile(r"^\|[\s:\-|]+\|$")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if not unicodedata.combining(c))


def plain_upper(s: str) -> str:
    """Accent-free upper-case letters and single spaces: the form used for fuzzy title matching."""
    return " ".join(re.sub(r"[^A-Z ]", " ", strip_accents(s).upper()).split())


def upper_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def is_table_row(line: str) -> bool:
    s = line.strip()
    return len(s) >= 2 and s.startswith("|") and s.endswith("|")


def normalize_markdown(md: str) -> str:
    """NFC, remove invisible characters, tidy spaces (also table padding), keep table structure."""
    md = _ZERO_WIDTH.sub("", nfc(md))
    out = []
    for line in md.splitlines():
        line = line.rstrip()
        if line.lstrip().startswith("|"):
            if _TABLE_SEP.match(line.strip()):
                line = "|" + "|".join("---" for _ in line.strip().strip("|").split("|")) + "|"
            else:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                line = "| " + " | ".join(cells) + " |"
        else:
            line = _MULTI_SPACE.sub(" ", line)
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


# ---- Vietnamese word segmentation (BM25 only; never used for embeddings) ----------------------
_segmenter = None


def segment(text: str) -> list[str]:
    """Lower-case underthesea tokens; compound words are joined with '_'. Queries and chunks must use this same function."""
    global _segmenter
    if _segmenter is None:
        from underthesea import word_tokenize
        _segmenter = word_tokenize
    out = _segmenter(nfc(text).replace("|", " "), format="text").lower().split()
    return [t for t in out if any(c.isalnum() for c in t)]


# ---- statement titles (also tolerant of OCR errors) ------------------------------------------
TITLE_RE = re.compile(
    r"^(BẢNG CÂN ĐỐI KẾ TOÁN|BÁO CÁO KẾT QUẢ|BÁO CÁO LƯU CHUYỂN|(BẢN )?THUYẾT MINH|"
    r"BÁO CÁO KIỂM TOÁN|BÁO CÁO CỦA BAN)"
)
TITLE_KEYS = ("BANG CAN DOI KE TOAN", "BAO CAO KET QUA", "BAO CAO LUU CHUYEN", "THUYET MINH",
              "BAO CAO KIEM TOAN", "BAO CAO CUA BAN")


def is_title(text: str) -> bool:
    """Statement title: exact regex first, then accent-free fuzzy match for OCR damage ('BẢNG GẦN ĐÓI KÉ TOÁN')."""
    if TITLE_RE.match(text):
        return True
    plain = plain_upper(text)
    if not plain or len(plain) > 70:
        return False
    return any(fuzz.partial_ratio(k, plain) >= 86 and len(plain) <= len(k) + 25 for k in TITLE_KEYS)


STATEMENT_KEYS = {
    "BS": "BANG CAN DOI KE TOAN",
    "IS": "KET QUA HOAT DONG KINH DOANH",
    "CF": "LUU CHUYEN TIEN TE",
    "NOTES": "THUYET MINH BAO CAO TAI CHINH",
}


def detect_statement(text: str, head_chars: int = 400):
    """'BS' | 'IS' | 'CF' | 'NOTES' | None, from the title near the start of a chunk or page."""
    head = plain_upper(text[:head_chars])
    best, score = None, 0
    for key, title in STATEMENT_KEYS.items():
        sc = fuzz.partial_ratio(title, head)
        if sc > score:
            best, score = key, sc
    return best if score >= 85 else None


# ---- report type / scope ----------------------------------------------------------------------
def report_scope(report_type) -> str:
    """BCTCHN and Hopnhat are consolidated, Riengle is separate; plain BCTC says nothing (check the cover page)."""
    t = strip_accents(report_type or "").lower()
    if t.endswith("hn") or "hopnhat" in t or "hop nhat" in t:
        return "consolidated"
    if "riengle" in t or "rieng le" in t:
        return "separate"
    return "unknown"


# ---- companies / aliases ------------------------------------------------------------------------
def load_companies(path) -> dict:
    """data/manifest/companies.csv -> {ticker: {company_name, aliases:[...], ...}}. Missing file -> {}."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = {r["ticker"].strip().upper(): r for r in csv.DictReader(f) if r.get("ticker")}
    for r in rows.values():
        r["aliases"] = [a.strip() for a in (r.get("aliases") or "").split("|") if a.strip()]
    return rows


def load_aliases(path) -> dict:
    return {t: r["aliases"] for t, r in load_companies(path).items()}
