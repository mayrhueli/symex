from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import sympy as sp
from sympy.utilities.lambdify import lambdify


@dataclass
class SRResult:
    expression_str: str
    sympy_expr: sp.Expr
    r2_train: float
    r2_test: float
    complexity: int
    feature_names: list[str]


def adaptive_tau(y_train: np.ndarray) -> float:
    """Relative tolerance scaled to target variance. See CLAUDE.md for rationale."""
    return max(1e-6, 0.02 * np.std(y_train))


def safe_sympify(expr_str: str, feature_names: list[str]) -> Optional[sp.Expr]:
    """
    Parse expr_str into a SymPy expression using a dual namespace:
      - positional aliases  x0, x1, ... xN
      - feature name aliases  bmi -> x2, etc.

    Returns None if the string cannot be parsed or contains unknown free symbols
    (unknown symbols are rejected, not silently set to 0 — see CLAUDE.md).
    """
    positional = {f"x{i}": sp.Symbol(f"x{i}") for i in range(len(feature_names))}
    named = {name: sp.Symbol(f"x{i}") for i, name in enumerate(feature_names)}
    namespace = {**positional, **named}

    try:
        expr = sp.sympify(expr_str, locals=namespace)
    except Exception:
        return None

    allowed_symbols = set(positional.values())
    free = expr.free_symbols
    unknown = free - allowed_symbols
    if unknown:
        return None

    return expr


def _make_lambda(expr: sp.Expr, feature_names: list[str]):
    symbols = [sp.Symbol(f"x{i}") for i in range(len(feature_names))]
    return lambdify(symbols, expr, modules=["numpy"])


def evaluate_expr(
    expr: sp.Expr,
    X: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    fn = _make_lambda(expr, feature_names)
    cols = [X[:, i] for i in range(X.shape[1])]
    return np.asarray(fn(*cols), dtype=float)
