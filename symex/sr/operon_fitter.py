from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score

from symex.schemas import SRFitConfig
from symex.sr.expression import SRResult, parse_expression

# PySR operator name -> PyOperon symbol. "cube" has no operon primitive and is skipped.
BINARY = {"+": "add", "-": "sub", "*": "mul", "/": "div"}
UNARY = {
    name: name
    for name in ("sin", "cos", "sqrt", "square", "abs", "exp", "log", "cbrt", "tan", "tanh")
}


def allowed_symbols(config: SRFitConfig) -> str:
    tokens = ["constant", "variable"]
    tokens += [BINARY[op] for op in config.pysr_binary_ops if op in BINARY]
    tokens += [UNARY[op] for op in config.pysr_unary_ops if op in UNARY]
    return ",".join(tokens)


def fit_operon(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: SRFitConfig,
    feature_names: list[str],
    seed: int = 0,
    n_iterations: int = 1000,
) -> SRResult:
    """Fit PyOperon (n_iterations = generations) and select from the Pareto
    front with the same score as the PySR backend."""
    from pyoperon.sklearn import SymbolicRegressor

    model = SymbolicRegressor(
        allowed_symbols=allowed_symbols(config),
        objectives=["r2", "length"],
        population_size=1000,
        pool_size=200,
        max_length=config.pysr_maxsize,
        generations=n_iterations,
        tournament_size=5,
        crossover_probability=0.9,
        mutation_probability=0.1,
        random_state=seed,
        max_time=0,  # no wall-clock limit, the generation limit applies
        n_threads=1,
    )
    model.fit(X_train, y_train)

    expr_str, complexity, r2_test = select_from_pareto(model, X_test, y_test, feature_names)
    r2_train = float(r2_score(y_train, model.predict(X_train)))

    return SRResult(
        expression_str=expr_str,
        sympy_expr=parse_expression(expr_str, feature_names),
        r2_train=r2_train,
        r2_test=r2_test,
        complexity=complexity,
        feature_names=feature_names,
    )


def select_from_pareto(
    model, X_test: np.ndarray, y_test: np.ndarray, feature_names: list[str]
) -> tuple[str, int, float]:
    best_score = float("-inf")
    best = None

    for entry in model.pareto_front_ or []:
        # A candidate that cannot be evaluated or printed is not eligible.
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
                best = (model.get_model_string(tree, names=feature_names), complexity, r2)
        except Exception:
            continue

    if best is not None:
        return best

    # Empty or unusable front: fall back to the single fitted model.
    y_pred = model.predict(X_test)
    r2_test = float(r2_score(y_test, y_pred)) if np.all(np.isfinite(y_pred)) else float("-inf")
    expr_str = model.get_model_string(model.model_, names=feature_names)
    complexity = int(getattr(model, "complexity_", len(expr_str)))
    return expr_str, complexity, r2_test