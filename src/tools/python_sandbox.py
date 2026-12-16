"""
AST-Safe Python Calculator Sandbox cho câu hỏi tính toán (Path B — Program-of-Thought).

Mục tiêu thiết kế:
- LLM nhỏ (3B–4B) rất dễ tính nhầm số học, chia đa thức CRC modulo-2, nhồi bit HDLC/CAN,
  hoặc đổi đơn vị (ms/µs, bit/byte, Mbit/s).
- Thay vì để LLM tính nhẩm, LLM chỉ sinh đoạn mã Python ngắn, sandbox kiểm tra AST
  chặt chẽ (chặn import/IO/dunder/exec) rồi thực thi trong tiến trình con có timeout cứng
  (mặc định 2.0 giây) kèm các hàm tiện ích chuẩn giáo trình Hoàng Minh Sơn.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from typing import Any


# Các tên biến/hàm dunder hoặc nguy hiểm bị cấm tuyệt đối
FORBIDDEN_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "breakpoint",
    "help",
    "exit",
    "quit",
    "memoryview",
    "type",
    "object",
    "super",
    "classmethod",
    "staticmethod",
    "property",
}

# Các loại node AST được phép dùng cho tính toán khoa học/kỹ thuật
ALLOWED_AST_NODES = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.FunctionDef,
    ast.Return,
    ast.arguments,
    ast.arg,
    ast.Lambda,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.JoinedStr,
    ast.FormattedValue,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    result: Any
    error: str | None = None
    code: str = ""


class SafeCodeValidator(ast.NodeVisitor):
    """Kiểm tra cú pháp AST trước khi cho phép thực thi."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, ALLOWED_AST_NODES):
            self.errors.append(f"Cú pháp không được phép trong sandbox: {type(node).__name__}")
            return
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_") or node.id in FORBIDDEN_NAMES:
            self.errors.append(f"Tên định danh bị cấm: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self.errors.append(f"Không được truy cập thuộc tính nội bộ: .{node.attr}")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        # Chống tính lũy thừa khổng lồ gây treo CPU/RAM
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            if isinstance(node.right.value, (int, float)) and abs(node.right.value) > 1000:
                self.errors.append(f"Số mũ quá lớn ({node.right.value}), bị chặn để tránh treo máy.")
        self.generic_visit(node)


def strip_code_fences(code: str) -> str:
    """Bóc khối ```python ... ``` nếu LLM trả về kèm Markdown fence."""
    text = code.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def validate_code(code: str) -> tuple[bool, str | None]:
    """Kiểm tra AST, trả về (is_valid, error_message)."""
    cleaned = strip_code_fences(code)
    if not cleaned:
        return False, "Đoạn mã Python rỗng."
    if len(cleaned) > 4000:
        return False, "Đoạn mã vượt quá 4000 ký tự."

    # Bỏ qua các dòng 'import math' / 'from math import ...' mà LLM hay viết theo thói quen vì math đã nạp sẵn
    sanitized_lines: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped == "import math" or stripped.startswith("from math import "):
            continue
        sanitized_lines.append(line)
    cleaned = "\n".join(sanitized_lines)

    try:
        tree = ast.parse(cleaned, mode="exec")
    except SyntaxError as exc:
        return False, f"Lỗi cú pháp Python: {exc}"

    validator = SafeCodeValidator()
    validator.visit(tree)
    if validator.errors:
        return False, "; ".join(validator.errors[:3])
    return True, None


# Runner chạy bên trong subprocess cô lập (cung cấp sẵn math + helper truyền thông công nghiệp)
_SUBPROCESS_RUNNER = textwrap.dedent(
    r"""
    import io, json, math, sys
    from contextlib import redirect_stdout

    def crc_remainder(data_bits: str, poly_bits: str) -> str:
        d = "".join(c for c in str(data_bits) if c in "01")
        p = "".join(c for c in str(poly_bits) if c in "01").lstrip("0")
        if not d or not p:
            raise ValueError("data_bits và poly_bits phải là chuỗi nhị phân không rỗng")
        r = len(p) - 1
        buf = list(d + "0" * r)
        for i in range(len(d)):
            if buf[i] == "1":
                for j in range(len(p)):
                    buf[i + j] = "0" if buf[i + j] == p[j] else "1"
        return "".join(buf[-r:]) if r > 0 else ""

    def crc_frame(data_bits: str, poly_bits: str) -> str:
        d = "".join(c for c in str(data_bits) if c in "01")
        return d + crc_remainder(d, poly_bits)

    def bit_stuff_hdlc(bits: str) -> str:
        s = "".join(c for c in str(bits) if c in "01")
        out, ones = [], 0
        for b in s:
            out.append(b)
            if b == "1":
                ones += 1
                if ones == 5:
                    out.append("0")
                    ones = 0
            else:
                ones = 0
        return "".join(out)

    def bit_stuff_can(bits: str) -> str:
        s = "".join(c for c in str(bits) if c in "01")
        if not s:
            return ""
        out, run_char, run_len = [], "", 0
        for b in s:
            out.append(b)
            if b == run_char:
                run_len += 1
            else:
                run_char, run_len = b, 1
            if run_len == 5:
                stuff = "0" if b == "1" else "1"
                out.append(stuff)
                run_char, run_len = stuff, 1
        return "".join(out)

    def even_parity(bits: str) -> str:
        s = "".join(c for c in str(bits) if c in "01")
        return "1" if s.count("1") % 2 == 1 else "0"

    def odd_parity(bits: str) -> str:
        s = "".join(c for c in str(bits) if c in "01")
        return "0" if s.count("1") % 2 == 1 else "1"

    def hamming_distance(a: str, b: str) -> int:
        sa = "".join(c for c in str(a) if c in "01")
        sb = "".join(c for c in str(b) if c in "01")
        if len(sa) != len(sb):
            raise ValueError("Hai chuỗi phải cùng độ dài")
        return sum(x != y for x, y in zip(sa, sb))

    def efficiency(data_bits: float, total_bits: float) -> float:
        return 100.0 * float(data_bits) / float(total_bits)

    safe_builtins = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "len": len, "range": range, "int": int, "float": float, "str": str,
        "bool": bool, "bin": bin, "hex": hex, "oct": oct, "pow": pow,
        "divmod": divmod, "enumerate": enumerate, "zip": zip, "list": list,
        "tuple": tuple, "dict": dict, "set": set, "sorted": sorted,
        "reversed": reversed, "print": print, "format": format, "map": map,
        "filter": filter, "all": all, "any": any,
    }

    env = {
        "__builtins__": safe_builtins,
        "math": math,
        "pi": math.pi,
        "e": math.e,
        "log": math.log,
        "log2": math.log2,
        "log10": math.log10,
        "sqrt": math.sqrt,
        "ceil": math.ceil,
        "floor": math.floor,
        "crc_remainder": crc_remainder,
        "crc_frame": crc_frame,
        "bit_stuff_hdlc": bit_stuff_hdlc,
        "bit_stuff_can": bit_stuff_can,
        "even_parity": even_parity,
        "odd_parity": odd_parity,
        "hamming_distance": hamming_distance,
        "efficiency": efficiency,
    }

    user_code = sys.stdin.read()
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            exec(compile(user_code, "<sandbox>", "exec"), env, env)
        raw_res = env.get("result", None)
        if raw_res is None and buf.getvalue().strip():
            # Mã chỉ print mà quên gán `result` -> lấy dòng in cuối cùng làm kết quả
            last = buf.getvalue().strip().splitlines()[-1].strip()
            try:
                raw_res = float(last) if any(ch in last for ch in ".eE") else int(last)
            except ValueError:
                raw_res = last
        if isinstance(raw_res, (int, float, str, bool, list, tuple, dict)) or raw_res is None:
            res_out = raw_res
        else:
            res_out = str(raw_res)
        print(json.dumps({"ok": True, "stdout": buf.getvalue().strip(), "result": res_out}, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"ok": False, "stdout": buf.getvalue().strip(), "result": None, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
    """
)


def execute_python_sandbox(code: str, timeout_seconds: float = 2.0) -> SandboxResult:
    """Kiểm tra AST và thực thi đoạn mã Python trong tiến trình con có timeout cứng."""
    cleaned = strip_code_fences(code)
    # Loại bỏ dòng 'import math' / 'from math import ...' thừa trước khi chạy
    sanitized_lines = [
        line for line in cleaned.splitlines()
        if not (line.strip() == "import math" or line.strip().startswith("from math import "))
    ]
    cleaned = "\n".join(sanitized_lines).strip()

    is_valid, err = validate_code(cleaned)
    if not is_valid:
        return SandboxResult(ok=False, stdout="", result=None, error=err, code=cleaned)

    try:
        proc = subprocess.run(
            [sys.executable, "-S", "-c", _SUBPROCESS_RUNNER],
            input=cleaned,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(
            ok=False,
            stdout="",
            result=None,
            error=f"Quá thời gian thực thi ({timeout_seconds}s).",
            code=cleaned,
        )
    except Exception as exc:
        return SandboxResult(
            ok=False,
            stdout="",
            result=None,
            error=f"Lỗi khởi chạy sandbox: {exc}",
            code=cleaned,
        )

    out_text = (proc.stdout or "").strip()
    if not out_text:
        err_text = (proc.stderr or "").strip() or f"Exit code {proc.returncode}"
        return SandboxResult(ok=False, stdout="", result=None, error=err_text, code=cleaned)

    try:
        payload = json.loads(out_text.splitlines()[-1])
        return SandboxResult(
            ok=bool(payload.get("ok")),
            stdout=str(payload.get("stdout", "")),
            result=payload.get("result"),
            error=payload.get("error"),
            code=cleaned,
        )
    except Exception as exc:
        return SandboxResult(
            ok=False,
            stdout=out_text,
            result=None,
            error=f"Không parse được kết quả sandbox: {exc}",
            code=cleaned,
        )
