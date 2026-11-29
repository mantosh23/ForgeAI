"""Safe AST-based arithmetic and percentage calculator tool (never uses eval/exec)."""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

MAX_EXPR_LENGTH = 500
MAX_EXPONENT = 100
MAX_BASE_FOR_POW = 1_000_000

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _preprocess_percentages(expr: str) -> str:
    """Rewrite safe percentage literals like `15% of 200` and `(10+5)%` into division."""
    updated = re.sub(
        r"(\d+(?:\.\d+)?)\s*%\s+of\s+",
        r"((\1 / 100.0)) * ",
        expr,
        flags=re.IGNORECASE,
    )
    updated = re.sub(
        r"(\d+(?:\.\d+)?|\([^()]+\))\s*%(?!\s*[\d(.])",
        r"(\1 / 100.0)",
        updated,
    )
    return updated


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_node(node.operand)))
    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT or abs(left) > MAX_BASE_FOR_POW:
                raise ValueError("Exponentiation bounds exceeded.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise ZeroDivisionError("Division by zero.")
        return float(op_fn(left, right))
    raise ValueError(f"Disallowed syntax element: {type(node).__name__}")


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a mathematical expression via strict AST whitelisting."""
    if not isinstance(expression, str) or not expression.strip():
        return {"ok": False, "expression": str(expression), "error": "Empty expression."}
    if len(expression) > MAX_EXPR_LENGTH:
        return {
            "ok": False,
            "expression": expression[:60],
            "error": "Expression exceeds maximum allowed length.",
        }

    normalized = _preprocess_percentages(expression.strip())
    try:
        tree = ast.parse(normalized, mode="eval")
        result = _eval_node(tree)
        if result != result or result in (float("inf"), float("-inf")):
            return {
                "ok": False,
                "expression": expression,
                "error": "Result is not finite.",
            }
        return {"ok": True, "expression": expression, "result": result}
    except ZeroDivisionError as exc:
        return {"ok": False, "expression": expression, "error": str(exc)}
    except (SyntaxError, ValueError, OverflowError, TypeError) as exc:
        return {"ok": False, "expression": expression, "error": str(exc)}
