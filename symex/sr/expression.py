from __future__ import annotations

from dataclasses import dataclass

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
    return max(1e-6, 0.02 * np.std(y_train))


def safe_sympify(expr_str: str, feature_names: list[str]) -> sp.Expr | None:
    """Parse expr_str with x0..xN and the feature names both mapped to x0..xN.

    Returns None if the string does not parse or uses an unknown symbol.
    Unknown symbols are rejected rather than treated as constants.
    """
    positional = {f"x{i}": sp.Symbol(f"x{i}") for i in range(len(feature_names))}
    named = {name: sp.Symbol(f"x{i}") for i, name in enumerate(feature_names)}

    try:
        expr = sp.sympify(expr_str, locals={**positional, **named})
    except Exception:
        return None

    if expr.free_symbols - set(positional.values()):
        return None
    return expr


def parse_expression(expr_str: str, feature_names: list[str]) -> sp.Expr:
    expr = safe_sympify(expr_str, feature_names)
    if expr is None:
        expr = sp.sympify(expr_str)
    return expr


def evaluate_expr(expr: sp.Expr, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    symbols = [sp.Symbol(f"x{i}") for i in range(len(feature_names))]
    fn = lambdify(symbols, expr, modules=["numpy"])
    cols = [X[:, i] for i in range(X.shape[1])]
    return np.asarray(fn(*cols), dtype=float)