from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score

from symex.sr.dataset_spec import DatasetSpec
from symex.sr.expression import SRResult, safe_sympify

# Map PySR operator names → PyOperon allowed_symbols tokens.
_PYSR_TO_OPERON_BINARY: dict[str, str] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
}
_PYSR_TO_OPERON_UNARY: dict[str, str] = {
    "sin": "sin",
    "cos": "cos",
    "sqrt": "sqrt",
    "square": "square",
    "abs": "abs",
    "exp": "exp",
    "log": "log",
    "cbrt": "cbrt",
    "tan": "tan",
    "tanh": "tanh",
    "cube": None,  # no direct operon primitive — skip
}


def _build_allowed_symbols(spec: DatasetSpec) -> str:
    tokens: list[str] = ["constant", "variable"]
    for op in spec.pysr_binary_ops:
        mapped = _PYSR_TO_OPERON_BINARY.get(op)
        if mapped:
            tokens.append(mapped)
    for op in spec.pysr_unary_ops:
        mapped = _PYSR_TO_OPERON_UNARY.get(op)
        if mapped:
            tokens.append(mapped)
    return ",".join(tokens)


def fit_operon(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    spec: DatasetSpec,
    feature_names: list[str],
    seed: int = 0,
    n_iterations: int = 1000,
) -> SRResult:
    """
    Fit symbolic regression using PyOperon and return a unified SRResult.

    n_iterations maps to PyOperon's ``generations`` parameter.
    Pareto-front selection uses: score = r2_test - 0.005 * complexity.
    """
    try:
        from pyoperon.sklearn import SymbolicRegressor
    except ImportError as exc:
        raise ImportError(
            "PyOperon is not installed. "
            "Install it with: pip install pyoperon"
        ) from exc

    allowed = _build_allowed_symbols(spec)

    model = SymbolicRegressor(
        allowed_symbols=allowed,
        objectives=["r2", "length"],
        population_size=1000,
        pool_size=200,
        max_length=spec.pysr_maxsize,
        generations=n_iterations,
        tournament_size=5,
        crossover_probability=0.9,
        mutation_probability=0.1,
        random_state=seed,
        max_time=0,  # no wall-clock limit; use generation limit
        n_threads=1,
    )
    model.fit(X_train, y_train)

    best_expr_str, best_complexity, best_r2_test = _select_from_pareto(
        model=model,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
    )

    sympy_expr = safe_sympify(best_expr_str, feature_names)
    if sympy_expr is None:
        import sympy as sp
        sympy_expr = sp.sympify(best_expr_str)

    y_train_pred = model.predict(X_train)
    r2_train = float(r2_score(y_train, y_train_pred))

    return SRResult(
        expression_str=best_expr_str,
        sympy_expr=sympy_expr,
        r2_train=r2_train,
        r2_test=best_r2_test,
        complexity=best_complexity,
        feature_names=feature_names,
    )


def _select_from_pareto(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> tuple[str, int, float]:
    """
    Select the best candidate from the Pareto front using:
        score = r2_test - 0.005 * complexity
    Falls back to model.model_ if the Pareto front is empty.
    """
    pf: list[dict] = model.pareto_front_ or []

    best_score = float("-inf")
    best: tuple[str, int, float] | None = None

    for entry in pf:
        try:
            tree = entry["tree"]
            y_pred = model.evaluate_model(tree, X_test)
            if not np.all(np.isfinite(y_pred)):
                continue
            r2 = float(r2_score(y_test, y_pred))
            complexity = int(entry.get("complexity", entry.get("length", 0)))
            score = r2 - 0.005 * complexity
            if score > best_score:
                best_score = score
                expr_str = model.get_model_string(tree, names=feature_names)
                best = (expr_str, complexity, r2)
        except Exception:
            continue

    if best is not None:
        return best

    # Single-model fallback using the fitted model_
    tree = model.model_
    y_pred = model.predict(X_test)
    r2_test = float(r2_score(y_test, y_pred)) if np.all(np.isfinite(y_pred)) else float("-inf")
    expr_str = model.get_model_string(tree, names=feature_names)
    complexity = int(getattr(model, "complexity_", len(expr_str)))
    return expr_str, complexity, r2_test
