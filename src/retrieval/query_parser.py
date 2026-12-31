"""Ticker/year extraction: alias dictionary + regex, with an optional LLM fallback."""
import re

from src.llm import loads_json

CIRCULAR_RE = re.compile(r"\b\d+/\d{4}/[A-ZĐ\-]+")          # 200/2014/TT-BTC is not a year
RANGE_RE = re.compile(
    r"(?:\b(?:từ|giai đoạn)\s+)?(?:năm\s+)?\b(20\d\d)\s*(?:-|–|—|\bđến(?:\s+năm)?|\btới(?:\s+năm)?)"
    r"\s*(20\d\d)\b", re.I)
YEAR_RE = re.compile(r"(?<![\d.,])(20\d\d)(?![\d]|[.,]\d)")


class QueryParser:
    def __init__(self, reports, aliases=None, llm=None):
        """reports: {report_id: (ticker, year)} from the index. aliases: {ticker: [names]} from companies.csv."""
        self.aliases = aliases or {}
        corpus = {t for t, _ in reports.values()}
        self.tickers = sorted(set(self.aliases) | corpus)
        years = [y for _, y in reports.values()]
        self.years = range(min(years) - 1, max(years) + 1)   # -1: comparative column
        self.llm = llm
        # Aliases and corpus must agree, otherwise a question can name a company that has no report (or the reverse).
        self.problems = {"tickers_without_reports": sorted(set(self.aliases) - corpus),
                         "reports_without_aliases": sorted(corpus - set(self.aliases)) if self.aliases else []}

    def rules(self, question):
        found = []
        for t in self.tickers:
            hit = re.search(rf"(?<!\w){re.escape(t)}(?!\w)", question)   # case-sensitive
            for name in self.aliases.get(t) or []:
                hit = hit or re.search(rf"(?<!\w){re.escape(name)}(?!\w)", question, re.I)
            if hit:
                found.append(t)
        text = CIRCULAR_RE.sub(" ", question)
        years = set()
        for a, b in RANGE_RE.findall(text):
            years.update(range(int(a), int(b) + 1))
        years.update(int(y) for y in YEAR_RE.findall(text))
        return found, sorted(y for y in years if y in self.years)

    def parse(self, question):
        tickers, years = self.rules(question)
        if self.llm and (not tickers or not years):
            prompt = (
                "Extract the company tickers and fiscal years a question asks about. "
                f"Known tickers: {', '.join(self.tickers)}. Return JSON "
                '{"tickers": [], "years": []}. Use empty lists when not stated; never guess.'
            )
            out = self.llm([{"role": "system", "content": prompt}, {"role": "user", "content": question}])
            try:
                data = loads_json(out["content"])
                tickers = tickers or [t for t in data.get("tickers", []) if t in self.tickers]
                years = years or sorted({int(y) for y in data.get("years", []) if int(y) in self.years})
            except (ValueError, TypeError, AttributeError):
                pass                       # keep the rule-based result
        return tickers, years

    @staticmethod
    def strip_years(question):
        text = RANGE_RE.sub(" ", question)
        text = re.sub(r"(?:\bnăm\s+)?" + YEAR_RE.pattern, " ", text)
        return re.sub(r"\s+", " ", text).strip()
