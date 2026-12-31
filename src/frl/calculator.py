"""Deterministic calculator: restricted expression evaluator (no eval/exec, only + - * / abs),
same-unit check (no silent conversion), divide-by-zero handling, and a full trace.
Uses the standard-library `ast` instead of simpleeval: nothing extra to install, and the allowed operations are explicit."""
import ast
import json
import operator
import re
from pathlib import Path
from typing import Any, Dict, Optional

from src.schemas import FRLResult

DEFAULT_FORMULAS_PATH = Path(__file__).resolve().parent / "formulas.json"
ALLOWED_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
ALLOWED_FUNCS = {"abs": abs}

_UNITS = {"vnd": "vnd", "vnđ": "vnd", "đồng": "vnd", "dong": "vnd", "nghìn đồng": "nghìn đồng",
          "ngàn đồng": "nghìn đồng", "triệu đồng": "triệu đồng", "tỷ đồng": "tỷ đồng"}


def load_formulas(path: Optional[Path | str] = None) -> Dict[str, Any]:
    return json.loads(Path(path or DEFAULT_FORMULAS_PATH).read_text(encoding="utf-8"))


def parse_vn_number(raw: Any) -> Optional[float]:
    """Vietnamese statement numbers -> float. Dots group thousands (1.234.567), parentheses mean negative.
    Returns None for non-numbers and for multi-dot IDs such as '5.5.1'. A single-dot decimal like '5.3' parses as 5.3,
    so the mapper only accepts cells that look like statement amounts (see mapper.NUM_CELL): a 'Thuyết minh'
    note reference must never be read as a value."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if s in {"", "-", "–", "—", "None", "nan"}:
        return None
    neg = (s.startswith("(") and s.endswith(")")) or s.startswith("-")
    s = s.strip("()- ").replace(" ", "")
    if not re.fullmatch(r"[\d.,]+", s):
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2:                                   # 1.234.567 or an ID like 5.5.1
            if not (all(len(p) == 3 for p in parts[1:]) and 1 <= len(parts[0]) <= 3):
                return None
            s = "".join(parts)
        elif len(parts[1]) == 3 and 1 <= len(parts[0]) <= 3:  # 1.234 -> 1234 (statement convention)
            s = "".join(parts)
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def _safe_eval(expr: str, names: Dict[str, float]) -> float:
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"undefined variable: {node.id}")
            return float(names[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BIN_OPS:
            return ALLOWED_BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY_OPS:
            return ALLOWED_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ALLOWED_FUNCS:
            return float(ALLOWED_FUNCS[node.func.id](*[_eval(a) for a in node.args]))
        raise ValueError(f"expression not allowed: {ast.dump(node)}")

    return _eval(ast.parse(expr, mode="eval"))


def canon_unit(unit: Optional[str]) -> str:
    u = re.sub(r"\s+", " ", (unit or "").strip().lower())
    return _UNITS.get(u, u)


def _err(indicator_id, error_type, message, **extra) -> FRLResult:
    return FRLResult(status="error", indicator_id=indicator_id, error_type=error_type, message=message, **extra)


def calculate_indicator(indicator_id: str, retrieved_vars: Dict[str, Dict[str, Any]],
                        formulas_path: Optional[Path | str] = None, ndigits: int = 2) -> FRLResult:
    """retrieved_vars: {"LNST_t": {"value": 523133024904, "unit": "VND", "source": "AGX | năm 2025 | trang 11"}, ...}"""
    formulas = load_formulas(formulas_path)
    if indicator_id not in formulas:
        return _err(indicator_id, "unknown_indicator", f"Unknown formula: {indicator_id}")
    spec = formulas[indicator_id]
    values: Dict[str, float] = {}
    units: Dict[str, str] = {}
    sources: Dict[str, str] = {}
    trace: list[str] = []

    for req in spec["required_vars"]:
        name = req["var"]
        item = retrieved_vars.get(name)
        if not item:
            return _err(indicator_id, "missing_input", f"Missing input: {req['label']} (mã số {req.get('code')})")
        num = parse_vn_number(item.get("value"))
        if num is None:
            why = item.get("source") or item.get("error") or ""
            return _err(indicator_id, "missing_input" if item.get("value") is None else "invalid_value",
                        f"No usable value for {req['label']} (mã số {req.get('code')}): {item.get('value')!r}. {why}".strip())
        values[name] = num
        units[name] = (item.get("unit") or "").strip()
        sources[name] = item.get("source", "")
        trace.append(f"{name} ({req['label']}): {num:,.0f} {units[name]}".strip())

    if spec.get("require_same_unit", True):              # never convert silently
        canon = {k: canon_unit(u) for k, u in units.items()}
        known = {u for u in canon.values() if u}
        missing = [k for k, u in canon.items() if not u]
        if known and missing:
            return _err(indicator_id, "unit_mismatch", f"Unit missing for {missing} while others have {sorted(known)}")
        if len(known) > 1:
            return _err(indicator_id, "unit_mismatch", f"Inputs are in different units: {units}")
        if not known:
            trace.append("Warning: the unit of the inputs was not found; the ratio is valid only if they share one unit")

    try:
        result = round(float(_safe_eval(spec["formula"], values)), ndigits)
    except ZeroDivisionError:
        return _err(indicator_id, "zero_division", "Division by zero: the denominator is 0.")
    except Exception as exc:                              # noqa: BLE001 - report, never crash a run
        return _err(indicator_id, "formula_error", f"Error evaluating {indicator_id}: {exc}")

    out_unit = next(iter(units.values()), "") if spec["unit"] == "same_as_input" else spec["unit"]
    trace.append(f"Formula: {spec['formula']} = {result} {out_unit}".strip())
    return FRLResult(status="ok", indicator_id=indicator_id, name=spec["name"], result=result, unit=out_unit,
                     inputs=values, input_units=units, trace=trace, sources=sources)
