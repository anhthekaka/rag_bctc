"""Offline tests: synthetic Docling files; embedder, tokenizer and LLM are stand-ins. No model download, no API key."""
import csv
import hashlib
import json

import pytest
from docling_core.types.doc import (BoundingBox, DoclingDocument, ProvenanceItem, Size, TableCell, TableData)

import run
from src.chunking.chunk import CHUNKERS, chunk_report, load_corpus, load_report
from src.indexing.embed import CachedEmbedder
from src.indexing.index import build_indexes
from src.llm import CachedLLM
from src.parsing.ingest import scan_raw
from src.parsing.parse import finalize
from src.pipeline import Pipeline, render_answer, run_specs, score
from src.retrieval.hybrid import pack_context, rrf, select_reports
from src.retrieval.query_parser import QueryParser
from src.schemas import Chunk
from src.text_utils import detect_statement, is_title, load_aliases, report_scope


def count(text):
    return len(text.split())


def embed(texts):
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        out.append(v)
    return out


def fake_llm(messages):
    return {"content": json.dumps({"status": "answered", "conclusion": "ok", "sources": ["S1", "S99"]}), "usage": None}


def prov(n):
    return ProvenanceItem(page_no=n, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 1))


def add_table(doc, rows, page, header=True):
    cells = [TableCell(text=t, start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=c,
                       end_col_offset_idx=c + 1, column_header=header and r == 0)
             for r, row in enumerate(rows) for c, t in enumerate(row)]
    doc.add_table(data=TableData(num_rows=len(rows), num_cols=len(rows[0]), table_cells=cells), prov=prov(page))


def make_report(path, ticker, year):
    doc = DoclingDocument(name=path.stem)
    for n in (1, 2):
        doc.add_page(page_no=n, size=Size(width=100, height=100))
    doc.add_heading("BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT", prov=prov(1))
    doc.add_text(label="text", text="Đơn vị tính: VND", prov=prov(1))
    rows = [["Chỉ tiêu", "Mã số", "Số cuối năm"]] + [
        [f"Khoản mục {i} của {ticker}", str(100 + i), f"{year}{i:03d}"] for i in range(30)]
    add_table(doc, rows, 1)
    doc.add_heading("THUYẾT MINH BÁO CÁO TÀI CHÍNH", prov=prov(2))
    doc.add_text(label="text", text=f"Công ty {ticker} ghi nhận doanh thu năm {year}. " * 30, prov=prov(2))
    doc.save_as_json(path)


def make_agx(path):
    """Realistic three-statement report (AGX 2025 figures) for the M3 tests."""
    doc = DoclingDocument(name=path.stem)
    for n in (1, 2, 3):
        doc.add_page(page_no=n, size=Size(width=100, height=100))
    head = ["Chỉ tiêu", "Mã số", "Thuyết minh", "Năm nay", "Năm trước"]
    doc.add_heading("BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT", prov=prov(1))
    doc.add_text(label="text", text="Đơn vị tính: VND", prov=prov(1))
    add_table(doc, [head, ["Tài sản ngắn hạn", "100", "", "1.385.574.177.125", "1.014.609.924.989"],
                    ["Nợ ngắn hạn", "310", "", "139.409.796.248", "132.769.562.104"],
                    ["Vốn chủ sở hữu", "400", "", "1.557.309.592.145", "1.062.667.509.241"]], 1)
    doc.add_heading("BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT", prov=prov(2))
    doc.add_text(label="text", text="Đơn vị tính: VND", prov=prov(2))
    add_table(doc, [head, ["Lợi nhuận gộp", "20", "", "656.639.663.960", "471.827.767.508"],
                    ["Lợi nhuận sau thuế", "60", "", "523.133.024.904", "344.627.956.341"]], 2)
    doc.add_heading("BÁO CÁO LƯU CHUYỂN TIỀN TỆ HỢP NHẤT", prov=prov(3))
    doc.add_text(label="text", text="Đơn vị tính: VND", prov=prov(3))
    add_table(doc, [head, ["Lưu chuyển tiền thuần từ HĐKD", "20", "", "408.711.210.362", "236.049.214.265"]], 3)
    doc.save_as_json(path)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    (root / "docling").mkdir()
    for ticker, year in [("VNM", 2022), ("VNM", 2023), ("SAB", 2023)]:
        make_report(root / "docling" / f"{ticker}_{year}_BCTCHN_da-kiem-toan.json", ticker, year)
    make_agx(root / "docling" / "AGX_2025_BCTCHN_da-kiem-toan.json")
    (root / "companies.csv").write_text(
        "ticker,company_name,aliases\nVNM,,Vinamilk|Sữa Việt Nam\nSAB,,Sabeco\nAGX,,Nông sản Xuất khẩu Sài Gòn\n",
        encoding="utf-8")
    c = {"paths": {"docling_json": str(root / "docling"), "index": str(root / "index"),
                   "cache": str(root / "cache"), "companies": str(root / "companies.csv"),
                   "results": str(root / "results")},
         "embedding": {"model": "stub", "batch_size": 8}, "chunk_tokens": 80, "overlap_tokens": 10,
         "context_tokens": 300, "candidates": 50, "rrf_k": 60, "llm": {"parser_fallback": False, "model": "stub"},
         "winners": {"chunker": "table", "retriever": "hybrid"}}
    build_indexes(load_corpus(c["paths"]["docling_json"]), c, embed, count)
    return c


# ---------------------------------------------------------------- chunking
@pytest.mark.parametrize("chunker", CHUNKERS)
def test_chunkers(cfg, chunker):
    report = load_corpus(cfg["paths"]["docling_json"])[0]
    chunks = chunk_report(report, chunker, count, 80, 10)
    assert chunks and all(isinstance(c, Chunk) and count(c.text) <= 80 and c.pages for c in chunks)
    assert all(f"Khoản mục {i} của" in "\n".join(c.text for c in chunks) for i in range(30))


def test_table_header_repeated_and_context_header(cfg):
    report = load_corpus(cfg["paths"]["docling_json"])[0]
    tables = [c for c in chunk_report(report, "table_aware", count, 80) if "Khoản mục" in c.text]
    assert len(tables) > 1 and all("Chỉ tiêu" in c.text and "Đơn vị tính" in c.text and c.pages == [1] for c in tables)
    tagged = [c for c in chunk_report(report, "table", count, 80, 0, True) if "Khoản mục" in c.text]
    assert all(c.text.startswith(f"[{report.ticker} | năm {report.year} | trang 1]") for c in tagged)


def test_table_without_flagged_header_keeps_data_rows_out_of_the_header(tmp_path):
    doc = DoclingDocument(name="x")
    doc.add_page(page_no=1, size=Size(width=1, height=1))
    add_table(doc, [["Tiền", "111", "88.361.297.428"], ["Phải thu", "130", "5.000.000"]], 1, header=False)
    doc.save_as_json(tmp_path / "VNM_2024_x.json")
    block = load_report(tmp_path / "VNM_2024_x.json").blocks[0]
    assert block.header_rows == [] and len(block.body_rows) == 2


def test_titles_survive_ocr_errors():
    assert is_title("BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT") and is_title("BẢNG GẦN ĐÓI KÉ TOÁN HỢP NHÀT")
    assert not is_title("Doanh thu tăng nhờ bán hàng trong năm")
    assert detect_statement("BẢNG GẦN ĐÓI KÉ TOÁN HỢP NHÀT\n| a |") == "BS"
    assert detect_statement("BÁO CÁO LƯU CHUYỂN TIỀN TỆ") == "CF"


# ---------------------------------------------------------------- ingest / parse
def test_ingest_scope_and_names(tmp_path):
    for name in ("VNM_2023_Hopnhat_Dakiemtoan", "MCM_2023_Riengle_Dakiemtoan", "XPH_2023_BCTC_da kiem toan",
                 "VTJ_2025_BCTCHN_da kiem toan", "weird name"):
        (tmp_path / f"{name}.pdf").write_bytes(b"%PDF-" + name.encode())
    docs = {d.doc_id: d for d in scan_raw(tmp_path)}
    assert docs["VNM_2023_Hopnhat_Dakiemtoan"].scope == "consolidated"
    assert docs["MCM_2023_Riengle_Dakiemtoan"].scope == "separate"
    assert docs["XPH_2023_BCTC_da-kiem-toan"].scope == "unknown"
    assert docs["VTJ_2025_BCTCHN_da-kiem-toan"].fiscal_year == 2025
    assert sum(not d.name_ok for d in docs.values()) == 1 and report_scope("BCTCHN") == "consolidated"


def test_parse_finalize_flags_thin_documents(tmp_path):
    doc = DoclingDocument(name="x")
    for n in (1, 2, 3):
        doc.add_page(page_no=n, size=Size(width=1, height=1))
    doc.add_text(label="text", text="ký", prov=prov(1))
    stats = finalize(doc, "X_2024_a", tmp_path)
    assert stats.n_pages == 3 and any("thin parse" in w for w in stats.warnings)
    assert "<!--PAGE:3-->" in (tmp_path / "X_2024_a.md").read_text(encoding="utf-8")
    make_report(tmp_path / "VNM_2023_a.json", "VNM", 2023)
    full = DoclingDocument.load_from_json(tmp_path / "VNM_2023_a.json")
    assert not finalize(full, "VNM_2023_a", tmp_path).warnings


# ---------------------------------------------------------------- retrieval
def test_parser_and_alias_check():
    reports = {"a": ("VNM", 2021), "b": ("SAB", 2025)}
    p = QueryParser(reports, {"VNM": ["Vinamilk"], "SAB": ["Sabeco"]})
    assert p.rules("Doanh thu của Vinamilk và SAB giai đoạn 2021-2023?") == (["SAB", "VNM"], [2021, 2022, 2023])
    assert p.rules("Theo Thông tư 200/2014/TT-BTC, BCTC 2022 của VNM") == (["VNM"], [2022])
    assert p.rules("Công ty can thiệp net nợ 2.023 tỷ") == ([], [])
    assert p.strip_years("ROE của VNM năm 2023?") == "ROE của VNM ?"
    assert not any(p.problems.values())
    bad = QueryParser(reports, {"VNM": [], "HNF": []}).problems
    assert bad["tickers_without_reports"] == ["HNF"] and bad["reports_without_aliases"] == ["SAB"]


def test_filter_fusion_budget(cfg):
    reports = {"a": ("VNM", 2022), "b": ("VNM", 2023), "c": ("SAB", 2023)}
    assert select_reports(reports, ["VNM"], [2023]) == {"b"} and select_reports(reports, ["VNM"], [2021]) == {"a"}
    assert select_reports(reports, [], []) is None and select_reports(reports, ["MSN"], [2023]) == set()
    assert rrf([["x", "y"], ["y", "z"]])[0][0] == "y"


def test_metrics():
    ranked = [Chunk(id="1", report_id="a", ticker="T", year=1, pages=[9], text=""),
              Chunk(id="2", report_id="a", ticker="T", year=1, pages=[1, 2], text="")]
    s = score(ranked, [{"report_id": "a", "page": 1}, {"report_id": "a", "page": 2}])
    assert s["recall@5"] == 1 and s["mrr"] == 0.5 and 0 < s["ndcg@5"] < 1


@pytest.mark.parametrize("name", ["M1", "M2", "R2", "R3", "R4", "R5"])
def test_rag_runs_and_answer_schema(cfg, name):
    out = Pipeline(cfg, run_specs(cfg)[name], embed, count, fake_llm).answer("So sánh Khoản mục 3 của VNM năm 2022 và 2023")
    assert out["answer"]["status"] == "answered" and out["context_tokens"] <= 300
    assert out["answer"]["sources"][1] == {"label": "S99", "invalid": True}
    assert "KẾT LUẬN" in render_answer(out)


def test_generation_tolerates_fenced_json_and_string_sources(cfg):
    def llm(messages):
        return {"content": '```json\n{"status": "answered", "conclusion": "ok", "sources": "S1"}\n```', "usage": None}
    out = Pipeline(cfg, run_specs(cfg)["M2"], embed, count, llm).answer("Khoản mục 3 của VNM năm 2023")
    assert [s["label"] for s in out["answer"]["sources"]] == ["S1"] and "invalid" not in out["answer"]["sources"][0]
    broken = Pipeline(cfg, run_specs(cfg)["M2"], embed, count, lambda m: {"content": "oops", "usage": None})
    assert broken.answer("Khoản mục 3 của VNM năm 2023")["answer"]["status"] == "invalid_output"


def test_split_covers_both_years_and_missing_report(cfg):
    pipe = Pipeline(cfg, run_specs(cfg)["M2"], embed, count, fake_llm)
    _, context, _, _ = pipe.retrieve("So sánh Khoản mục 3 của VNM năm 2022 và 2023")
    assert {(c.ticker, c.year) for c in context} == {("VNM", 2022), ("VNM", 2023)}
    assert pipe.answer("Doanh thu MSN năm 2023")["answer"]["status"] == "insufficient_data"


# ---------------------------------------------------------------- llm / embedding cache
def test_llm_cache_and_retry(tmp_path):
    llm = CachedLLM("m", tmp_path, api_key_env="NOPE", sleep=lambda s: None)
    messages = [{"role": "user", "content": "x"}]
    (llm.dir / f"{llm._key(messages)}.json").write_text('{"content": "c"}')
    assert llm(messages) == {"content": "c"}


def test_embedding_cache_resumes(tmp_path):
    calls = []

    def counting(texts):
        calls.append(len(texts))
        return embed(texts)

    cached = CachedEmbedder(counting, "m", tmp_path / "e.sqlite", commit_every=2)
    first = cached(["a b", "c d", "e f", "a b"])
    assert calls == [2, 1] and cached.misses == 3          # duplicates embedded once, committed in batches
    again = CachedEmbedder(counting, "m", tmp_path / "e.sqlite")(["c d", "e f"])
    assert calls == [2, 1] and again == [first[1], first[2]]


# ---------------------------------------------------------------- M3
def m3_llm(route):
    def llm(messages):
        text = messages[-1]["content"]
        if "bộ phân loại" in text:
            return {"content": json.dumps(route), "usage": None}
        if "Python Sandbox" in text:
            return {"content": json.dumps({"conclusion": "ROE năm 2025 là 39.93%", "explanation": "Sinh lời tốt."}),
                    "usage": None}
        return fake_llm(messages)
    return llm


ROE = 523133024904 / ((1557309592145 + 1062667509241) / 2) * 100


def test_m3_calculates_with_python(cfg):
    route = {"needs_frl": True, "indicator_id": "ROE", "ticker": "AGX", "year": 2025}
    rec = Pipeline(cfg, run_specs(cfg)["M3"], embed, count, m3_llm(route)).answer("ROE của AGX năm 2025 là bao nhiêu?")
    assert rec["m3"]["path"] == "frl" and rec["frl"]["status"] == "ok"
    assert rec["frl"]["result"] == pytest.approx(round(ROE, 2), abs=0.006)
    assert any("cột so sánh" in s["source"] for s in rec["answer"]["sources"])      # 2024 equity from the 2025 report
    assert rec["answer"]["status"] == "answered" and rec["answer"]["formula"] and rec["checks"]["unverified_numbers"] == []
    assert "SỐ LIỆU VÀ PHÉP TÍNH" in render_answer(rec)


def test_m3_gross_margin_and_cfo_use_the_right_statement(cfg):
    spec = run_specs(cfg)["M3"]
    gm = Pipeline(cfg, spec, embed, count, m3_llm({"needs_frl": True, "indicator_id": "GROSS_MARGIN"})
                  ).answer("Biên lợi nhuận gộp của AGX năm 2025?")
    assert gm["frl"]["inputs"]["LNG_t"] == 656639663960.0 and "DTT_t" not in gm["frl"]["inputs"] or gm["frl"]["status"] == "error"
    cfo = Pipeline(cfg, spec, embed, count, m3_llm({"needs_frl": True, "indicator_id": "CFO_TO_NP"})
                   ).answer("Tỷ lệ dòng tiền HĐKD trên lợi nhuận sau thuế của AGX năm 2025?")
    assert cfo["frl"]["status"] == "error" and cfo["answer"]["status"] == "insufficient_data"   # no revenue code 10 here


def test_m3_missing_data_is_not_guessed(cfg):
    rec = Pipeline(cfg, run_specs(cfg)["M3"], embed, count,
                   m3_llm({"needs_frl": True, "indicator_id": "QUICK_RATIO"})).answer("Hệ số thanh toán nhanh của AGX năm 2025?")
    assert rec["frl"]["error_type"] == "missing_input" and rec["answer"]["status"] == "insufficient_data"
    assert rec["answer"]["numbers"] == [] and rec["usage"] is None            # no LLM prose is generated for errors


@pytest.mark.parametrize("route,question,reason", [
    ({"needs_frl": False}, "Tổng tài sản của AGX năm 2025?", "no calculation"),
    ({"needs_frl": True, "indicator_id": "ABS_CHANGE"}, "Chênh lệch của AGX năm 2025?", "not supported"),
    ({"needs_frl": True, "indicator_id": "ROE"}, "ROE của AGX?", "exactly one ticker"),
    (None, "ROE của AGX năm 2025?", "no valid JSON")])
def test_m3_falls_back_to_m2(cfg, route, question, reason):
    llm = (lambda m: {"content": "nonsense", "usage": None}) if route is None else m3_llm(route)
    rec = Pipeline(cfg, run_specs(cfg)["M3"], embed, count, llm).answer(question)
    assert rec["m3"]["path"] == "rag_fallback" and reason in rec["m3"]["reason"] and "frl" not in rec


# ---------------------------------------------------------------- CLI
def ctx_for(cfg):
    return run.Context(cfg, embed, count, lambda: fake_llm)


def test_grid_is_dev_only_and_writes_per_question_rows(cfg, tmp_path):
    q = tmp_path / "q.jsonl"
    gold = [{"report_id": "VNM_2023_BCTCHN_da-kiem-toan", "page": 1}]
    q.write_text(json.dumps({"id": "q1", "question": "Khoản mục 3 của VNM năm 2023", "gold": gold}) + "\n")
    with pytest.raises(SystemExit):
        run.main(["grid", "--questions", str(q), "--out", str(tmp_path / "g.csv")], ctx_for(cfg))   # no split field
    q.write_text(json.dumps({"id": "q1", "split": "dev", "question": "Khoản mục 3 của VNM năm 2023", "gold": gold}) + "\n")
    run.main(["grid", "--questions", str(q), "--out", str(tmp_path / "g.csv")], ctx_for(cfg))
    assert len((tmp_path / "g.csv").read_text().splitlines()) == 20            # header + 18 + split
    per = list(csv.DictReader(open(tmp_path / "g_per_question.csv", encoding="utf-8")))
    assert len(per) == 19 and per[0]["id"] == "q1" and per[0]["parsed_tickers"] == "VNM"
    assert json.loads((tmp_path / "g.meta.json").read_text())["n_questions"] == 1


def test_run_and_ask_commands(cfg, tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_text("\n".join(json.dumps({"id": i, "split": s, "question": "Khoản mục 3 của VNM năm 2023"})
                           for i, s in (("a", "dev"), ("b", "test"))) + "\n")
    out = run.main(["run", "--run", "M2", "--questions", str(q), "--split", "test", "--out", str(tmp_path / "r.jsonl")],
                   ctx_for(cfg))
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["b"] and out.with_suffix(".meta.json").exists()
    assert run.main(["ask", "Khoản mục 3 của VNM năm 2023", "--run", "M1"], ctx_for(cfg))["answer"]["status"] == "answered"


def test_aliases_loader(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("ticker,company_name,aliases\nvnm,,Vinamilk|Sữa Việt Nam\nBTT,,\n", encoding="utf-8")
    assert load_aliases(p) == {"VNM": ["Vinamilk", "Sữa Việt Nam"], "BTT": []} and load_aliases(tmp_path / "x") == {}
