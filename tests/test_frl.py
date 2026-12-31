"""Financial Reasoning Layer: formulas, edge cases, extraction rules, prompts. Fixtures are AGX 2025 figures (VND)."""
import json

import pytest

from src.frl.calculator import calculate_indicator, load_formulas, parse_vn_number
from src.frl.mapper import (_extract_with_llm, _extract_with_regex, _value_cells, detect_unit,
                            fetch_variables_from_rag)
from src.frl.prompts import format_extraction_prompt, format_generation_prompt, format_routing_prompt
from src.schemas import FRLResult

V = dict(TSNH=1385574177125, NNH=139409796248, HTK=230671980047, TTS=1701357912418, TTS1=1201306138454,
         NPT=144048320273, VCSH=1557309592145, VCSH1=1062667509241, DTT=1987879067346, DTT1=1568192815561,
         LNG=656639663960, LNST=523133024904, LNST1=344627956341, CFO=408711210362)


def var(value, unit="VND", source="AGX | năm 2025 | trang 7"):
    return {"value": value, "unit": unit, "source": source}


CASES = {
    "CURRENT_RATIO": ({"TSNH_t": var(V["TSNH"]), "NNH_t": var(V["NNH"])}, V["TSNH"] / V["NNH"]),
    "QUICK_RATIO": ({"TSNH_t": var(V["TSNH"]), "HTK_t": var(V["HTK"]), "NNH_t": var(V["NNH"])},
                    (V["TSNH"] - V["HTK"]) / V["NNH"]),
    "DEBT_RATIO": ({"NPT_t": var(V["NPT"]), "TTS_t": var(V["TTS"])}, V["NPT"] / V["TTS"] * 100),
    "DEBT_TO_EQUITY": ({"NPT_t": var(V["NPT"]), "VCSH_t": var(V["VCSH"])}, V["NPT"] / V["VCSH"]),
    "GROSS_MARGIN": ({"LNG_t": var(V["LNG"]), "DTT_t": var(V["DTT"])}, V["LNG"] / V["DTT"] * 100),
    "ROS": ({"LNST_t": var(V["LNST"]), "DTT_t": var(V["DTT"])}, V["LNST"] / V["DTT"] * 100),
    "ROA": ({"LNST_t": var(V["LNST"]), "TTS_t": var(V["TTS"]), "TTS_t_1": var(V["TTS1"])},
            V["LNST"] / ((V["TTS"] + V["TTS1"]) / 2) * 100),
    "ROE": ({"LNST_t": var(V["LNST"]), "VCSH_t": var(V["VCSH"]), "VCSH_t_1": var(V["VCSH1"])},
            V["LNST"] / ((V["VCSH"] + V["VCSH1"]) / 2) * 100),
    "REV_GROWTH_YOY": ({"DTT_t": var(V["DTT"]), "DTT_t_1": var(V["DTT1"])}, (V["DTT"] - V["DTT1"]) / V["DTT1"] * 100),
    "NP_GROWTH_YOY": ({"LNST_t": var(V["LNST"]), "LNST_t_1": var(V["LNST1"])},
                      (V["LNST"] - V["LNST1"]) / V["LNST1"] * 100),
    "CFO_TO_NP": ({"CFO_t": var(V["CFO"]), "LNST_t": var(V["LNST"])}, V["CFO"] / V["LNST"]),
    "ABS_CHANGE": ({"VAL_t": var(V["DTT"]), "VAL_t_1": var(V["DTT1"])}, V["DTT"] - V["DTT1"]),
}


def test_twelve_formulas_all_covered():
    assert set(CASES) == set(load_formulas()) and len(CASES) == 12


@pytest.mark.parametrize("name", sorted(CASES))
def test_formula(name):
    inputs, expected = CASES[name]
    r = calculate_indicator(name, inputs)
    assert isinstance(r, FRLResult) and r.status == "ok", r.message
    assert r.result == pytest.approx(round(expected, 2), abs=0.006)
    assert r.trace and r.sources
    if name == "ABS_CHANGE":
        assert r.unit == "VND"


def test_zero_denominator():
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100), "NNH_t": var(0)})
    assert r.status == "error" and r.error_type == "zero_division"


def test_missing_variable_and_unusable_value():
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100)})
    assert r.error_type == "missing_input" and "310" in r.message
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100), "NNH_t": {"value": None, "unit": "", "source": "x"}})
    assert r.error_type == "missing_input"
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100), "NNH_t": var("abc")})
    assert r.error_type == "invalid_value"


def test_units_are_never_converted():
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100, "tỷ đồng"), "NNH_t": var(50, "VND")})
    assert r.error_type == "unit_mismatch"
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100, ""), "NNH_t": var(50, "VND")})
    assert r.error_type == "unit_mismatch"                       # a missing unit next to a known one is an error
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100, "đồng"), "NNH_t": var(50, "VND")})
    assert r.status == "ok"                                       # synonyms of the same unit are fine
    r = calculate_indicator("CURRENT_RATIO", {"TSNH_t": var(100, ""), "NNH_t": var(50, "")})
    assert r.status == "ok" and any("unit" in t.lower() for t in r.trace)


def test_unknown_indicator_and_unsafe_formula(tmp_path):
    assert calculate_indicator("NOPE", {}).error_type == "unknown_indicator"
    bad = {"EVIL": {"name": "x", "formula": "__import__('os').system('echo hi')", "unit": "lần",
                    "required_vars": [{"var": "A", "label": "a", "code": "1", "report": None, "period": "t"}]}}
    p = tmp_path / "f.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    r = calculate_indicator("EVIL", {"A": var(1)}, formulas_path=p)
    assert r.error_type == "formula_error"


def test_parse_vn_number():
    assert parse_vn_number("1.385.574.177.125") == 1385574177125.0
    assert parse_vn_number("(43.196.492)") == -43196492.0
    assert parse_vn_number("9,94") == 9.94 and parse_vn_number("1.234,5") == 1234.5
    assert parse_vn_number("5.5.1") is None and parse_vn_number("-") is None and parse_vn_number("abc") is None


# ---------------------------------------------------------------- mapper: extraction rules
BS = """[AGX | năm 2025 | trang 7]
BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT
Đơn vị tính: VND
| Chỉ tiêu | Mã số | Thuyết minh | 31/12/2025 | 01/01/2025 |
| 6. Phải thu ngắn hạn khác | 136 | 5.5.1 | 14.396.579.705 | 10.692.493.781 |
| 2. Các khoản tương đương tiền | 112 | | - | - |
| 5. Phải thu về cho vay | 135 | 5.3 | 7.500.000 |
"""


def chunk(text, year=2025, pages=(7,)):
    return {"text": text, "ticker": "AGX", "year": year, "pages": list(pages)}


def test_row_values_skip_note_column():
    assert _value_cells("| x | 136 | 5.5.1 | 14.396.579.705 | 10.692.493.781 |", "136") == [14396579705.0, 10692493781.0]
    assert _value_cells("| x | 112 | | - | - |", "112") == [0.0, 0.0]               # dash = explicit zero
    assert _value_cells("| x | 135 | 5.3 | 7.500.000 |", "135") is None              # one number: ambiguous, refuse


def test_regex_extraction_picks_the_right_column():
    got = _extract_with_regex([chunk(BS)], "136", "BS", 2025)
    assert got["value"] == 14396579705.0 and got["unit"] == "VND" and "trang 7" in got["source"]
    # the 2026 report holds 2025 as its comparative column
    got = _extract_with_regex([chunk(BS, year=2026)], "136", "BS", 2025)
    assert got["value"] == 10692493781.0 and "cột so sánh" in got["source"]
    assert _extract_with_regex([chunk(BS, year=2030)], "136", "BS", 2025) is None   # wrong year
    assert _extract_with_regex([chunk(BS)], "135", "BS", 2025) is None


CF = "BÁO CÁO LƯU CHUYỂN TIỀN TỆ HỢP NHẤT\nĐơn vị tính: VND\n| Chỉ tiêu | Mã số | Thuyết minh | Năm 2025 | Năm 2024 |\n| Lưu chuyển tiền thuần từ HĐKD | 20 | | 408.711.210.362 | 236.049.214.265 |\n"
IS = "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT\nĐơn vị tính: VND\n| Chỉ tiêu | Mã số | Thuyết minh | Năm 2025 | Năm 2024 |\n| Lợi nhuận gộp | 20 | | 656.639.663.960 | 471.827.767.508 |\n"


def test_income_statement_and_cash_flow_share_code_20():
    assert _extract_with_regex([chunk(CF), chunk(IS)], "20", "IS", 2025)["value"] == 656639663960.0
    assert _extract_with_regex([chunk(CF), chunk(IS)], "20", "CF", 2025)["value"] == 408711210362.0
    untitled = "| Lợi nhuận gộp | 20 | | 656.639.663.960 | 471.827.767.508 |"
    assert _extract_with_regex([chunk(untitled)], "20", "IS", 2025) is None        # 2-digit code needs a title


def test_detect_unit():
    assert detect_unit("Đơn vị tính: triệu đồng\n| a |") == "triệu đồng"
    assert detect_unit("| Chỉ tiêu | 31/12/2025 VND |") == "VND"
    assert detect_unit("hợp đồng xây dựng") == ""                                  # 'đồng' inside a word is not a unit


def test_llm_value_must_be_grounded():
    chunks = [chunk(BS)]
    good = _extract_with_llm(lambda p: '{"value": "14.396.579.705", "unit": "VND", "page": 7}', chunks, "x", "136", "AGX", 2025)
    assert good["value"] == 14396579705.0
    invented = _extract_with_llm(lambda p: '{"value": 99999, "unit": "VND", "page": 7}', chunks, "x", "136", "AGX", 2025)
    assert invented is None
    assert _extract_with_llm(lambda p: "not json", chunks, "x", "136", "AGX", 2025) is None


def test_fetch_variables_uses_comparative_column_for_missing_previous_year():
    bs = BS.replace("| 6. Phải thu ngắn hạn khác | 136 | 5.5.1 | 14.396.579.705 | 10.692.493.781 |",
                    "| Tổng cộng tài sản | 270 | | 1.701.357.912.418 | 1.201.306.138.454 |")
    seen = []

    def retriever(query, ticker, year, top_k=5):
        seen.append(year)
        return [chunk(bs, year=2025)]               # the 2024 report is missing: the filter already fell back to 2025

    out = fetch_variables_from_rag(retriever, "ROA", "AGX", 2025)
    assert seen == [2025, 2025, 2024]
    assert out["TTS_t"]["value"] == V["TTS"] and out["TTS_t_1"]["value"] == V["TTS1"]
    assert "cột so sánh" in out["TTS_t_1"]["source"] and out["LNST_t"]["value"] is None      # IS row not retrieved


def test_prompts_do_not_crash_on_json_braces():
    assert "AGX" in format_routing_prompt("ROE của AGX năm 2025?")
    assert "136" in format_extraction_prompt("Phải thu", "136", "AGX", 2025, "ctx {with braces}")
    ok = calculate_indicator("CURRENT_RATIO", CASES["CURRENT_RATIO"][0])
    bad = calculate_indicator("CURRENT_RATIO", {})
    assert "Python Sandbox" in format_generation_prompt("q", ok) and "lỗi" in format_generation_prompt("q", bad)
    assert "lỗi" in format_generation_prompt("q", bad.model_dump())                          # dicts work too
