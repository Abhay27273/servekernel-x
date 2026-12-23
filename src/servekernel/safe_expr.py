"""Tiny arithmetic evaluator for spec `sol` formulas (bytes / flops as functions of shape params).

No attribute access, no subscripts, no comprehensions; calls only to a fixed allowlist. Spec files are
authored by us, but the generator copies them into task dirs, so the evaluator is kept inert on purpose.
"""
from __future__ import annotations

import ast
import math
import operator

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"max": max, "min": min, "abs": abs, "ceil": math.ceil, "sqrt": math.sqrt, "log2": math.log2}
MAX_LEN = 500
MAX_POW = 64


class ExprError(ValueError):
    pass


def _parse(expr: str) -> ast.AST:
    if not isinstance(expr, str) or len(expr) > MAX_LEN:
        raise ExprError(f"expression must be a string of at most {MAX_LEN} chars")
    try:
        return ast.parse(expr.strip(), mode="eval").body
    except SyntaxError as e:
        raise ExprError(f"syntax error in {expr!r}: {e.msg}") from e


def names_in(expr: str) -> set[str]:
    """Free variable names used by `expr` (function names excluded)."""
    out: set[str] = set()
    for n in ast.walk(_parse(expr)):
        if isinstance(n, ast.Name) and n.id not in _FUNCS:
            out.add(n.id)
    return out


def eval_expr(expr: str, env: dict) -> float:
    return _ev(_parse(expr), env)


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ExprError(f"non-numeric value {v!r}")
    return v


def _ev(node: ast.AST, env: dict):
    if isinstance(node, ast.Constant):
        return _num(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ExprError(f"unknown name {node.id!r}")
        return _num(env[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _ev(node.left, env), _ev(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POW:
            raise ExprError("exponent too large")
        try:
            return _BIN[type(node.op)](left, right)
        except ZeroDivisionError as e:
            raise ExprError("division by zero") from e
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_ev(node.operand, env))
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS) or node.keywords or not node.args:
            raise ExprError("only max/min/abs/ceil/sqrt/log2 with positional args are allowed")
        return _FUNCS[node.func.id](*[_ev(a, env) for a in node.args])
    raise ExprError(f"disallowed syntax: {type(node).__name__}")
