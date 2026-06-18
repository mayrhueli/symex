from __future__ import annotations

from dataclasses import dataclass, field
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


def analyse_expression(expr: sp.Expr, feature_names: list[str]) -> dict:
    """
    Return structural metadata about a SymPy expression:
      - n_terms: number of additive terms
      - operators: set of operator names present
      - active_features: feature names that appear (as x0..xN)
      - is_linear: True when all active features appear with power <= 1
      - symbolic_derivatives: dict mapping feature name -> derivative string
    """
    positional_to_name = {f"x{i}": name for i, name in enumerate(feature_names)}
    symbols = [sp.Symbol(f"x{i}") for i in range(len(feature_names))]

    terms = sp.Add.make_args(expr)
    n_terms = len(terms)

    ops: set[str] = set()
    for node in sp.preorder_traversal(expr):
        ops.add(type(node).__name__)
    ops.discard("Symbol")
    ops.discard("Integer")
    ops.discard("Float")
    ops.discard("Rational")
    ops.discard("One")
    ops.discard("NegativeOne")
    ops.discard("Zero")

    active_syms = expr.free_symbols
    active_features = [
        positional_to_name[s.name]
        for s in symbols
        if s in active_syms and s.name in positional_to_name
    ]

    is_linear = all(
        sp.degree(expr, s) <= 1
        for s in symbols
        if s in active_syms
    )

    derivatives = {}
    for sym, name in zip(symbols, feature_names):
        if sym in active_syms:
            d = sp.diff(expr, sym)
            derivatives[name] = str(d)

    return {
        "n_terms": n_terms,
        "operators": sorted(ops),
        "active_features": active_features,
        "is_linear": is_linear,
        "symbolic_derivatives": derivatives,
    }
