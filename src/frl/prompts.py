"""Prompts for M3. Placeholders are filled with str.replace, NOT str.format: the JSON examples contain braces."""
import json
from typing import Any, Dict

INDICATORS = ("CURRENT_RATIO, QUICK_RATIO, DEBT_RATIO, DEBT_TO_EQUITY, GROSS_MARGIN, ROS, ROA, ROE, "
              "REV_GROWTH_YOY, NP_GROWTH_YOY, CFO_TO_NP, ABS_CHANGE")

ROUTING_PROMPT = """Bạn là bộ phân loại câu hỏi tài chính. Đọc câu hỏi dưới đây và chỉ trả về JSON hợp lệ:
- Nếu chỉ tra cứu số có sẵn (không cần tính toán):
  {"needs_frl": false}
- Nếu cần tính tỷ số, tăng trưởng hoặc chênh lệch:
  {
    "needs_frl": true,
    "indicator_id": "<1 trong: __INDICATORS__>",
    "ticker": "<mã cổ phiếu viết hoa, ví dụ VNM>",
    "year": <năm chính dạng số nguyên>
  }

Câu hỏi: __QUESTION__
Chỉ trả về JSON, không giải thích thêm."""

EXTRACTION_PROMPT = """Trích xuất chính xác giá trị của chỉ tiêu sau từ các đoạn BCTC bên dưới.
- Chỉ tiêu: __LABEL__ (Mã số TT200: __CODE__)
- Doanh nghiệp: __TICKER__
- Năm cần lấy: __YEAR__
Mỗi đoạn ghi rõ báo cáo của năm nào. Nếu báo cáo là của năm sau năm cần lấy, hãy lấy số ở CỘT SO SÁNH (năm trước).
Chỉ chép số đúng như in trong đoạn trích, không tính toán, không sửa số.

Đoạn trích:
__CONTEXT__

Chỉ trả về JSON hợp lệ:
{"value": <số hoặc chuỗi số nguyên bản>, "unit": "<đơn vị ghi ở đầu bảng, ví dụ triệu đồng/tỷ đồng/VND>", "page": <số trang nguyên>}
Nếu không thấy số liệu phù hợp, trả về {"value": null, "unit": "", "page": null}."""

GENERATION_PROMPT = """Bạn là trợ lý phân tích Báo cáo tài chính. Chỉ dựa trên kết quả từ Python Sandbox bên dưới
(không tự tính lại, không thêm số nào khác ngoài các số trong đó). Viết hai phần, trả về JSON:
{"conclusion": "<KẾT LUẬN: trả lời trực tiếp câu hỏi>", "explanation": "<GIẢI THÍCH: ý nghĩa tài chính ngắn gọn>"}
Hai phần còn lại (SỐ LIỆU VÀ PHÉP TÍNH, NGUỒN) do chương trình tự ghép từ Python Sandbox, bạn không cần viết.

Gợi ý cho phần kết luận: __HINT__

Dữ liệu từ Python Sandbox:
__FRL_OUTPUT__

Câu hỏi gốc: __QUESTION__"""


def format_routing_prompt(question: str) -> str:
    return ROUTING_PROMPT.replace("__INDICATORS__", INDICATORS).replace("__QUESTION__", question)


def format_extraction_prompt(var_label, code, ticker, year, context) -> str:
    return (EXTRACTION_PROMPT.replace("__LABEL__", str(var_label)).replace("__CODE__", str(code or "không cố định"))
            .replace("__TICKER__", str(ticker)).replace("__YEAR__", str(year)).replace("__CONTEXT__", context))


def format_generation_prompt(question: str, frl_result: Any) -> str:
    """Works for status 'ok' and 'error' (no KeyError on error results)."""
    r: Dict[str, Any] = frl_result.model_dump() if hasattr(frl_result, "model_dump") else dict(frl_result)
    if r.get("status") == "ok":
        hint = f"Trả lời trực tiếp câu hỏi kèm kết quả {r['result']} {r['unit']}."
    else:
        hint = f"Nêu rõ chưa thể tính toán do lỗi: {r.get('message', 'không rõ nguyên nhân')}."
    return (GENERATION_PROMPT.replace("__HINT__", hint)
            .replace("__FRL_OUTPUT__", json.dumps(r, ensure_ascii=False, indent=2))
            .replace("__QUESTION__", question))
