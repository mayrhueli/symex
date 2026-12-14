from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import r2_score

from symex.schemas import SRFitConfig
from symex.sr.expression import SRResult, parse_expression

SRBackend = Literal["pysr", "operon"]


def fit_sr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: SRFitConfig,
    feature_names: list[str],
    seed: int = 0,
    n_iterations: int = 40,
    backend: SRBackend = "pysr",
) -> SRResult:
    if backend == "pysr":
        return fit_pysr(X_train, y_train, X_test, y_test, config, feature_names, seed, n_iterations)
    if backend == "operon":
        from symex.sr.operon_fitter import fit_operon

        # operon counts generations, PySR counts iterations
        return fit_operon(
            X_train, y_train, X_test, y_test, config, feature_names, seed, n_iterations * 25
        )
    raise ValueError(f"Unknown SR backend: {backend!r}. Choose 'pysr' or 'operon'.")


def fit_pysr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: SRFitConfig,
    feature_names: list[str],
    seed: int = 0,
    n_iterations: int = 40,
) -> SRResult:
    """Fit PySR and pick the Pareto-front equation with the best
    r2_test - 0.005 * complexity."""
    from pysr import PySRRegressor

    model = PySRRegressor(
        binary_operators=config.pysr_binary_ops,
        unary_operators=config.pysr_unary_ops if config.pysr_unary_ops else [],
        parsimony=config.pysr_parsimony,
        maxsize=config.pysr_maxsize,
        populations=config.populations,
        niterations=n_iterations,
        random_state=seed,
        verbosity=0,
        parallelism="serial",  # avoids Julia threading conflicts in containers
        temp_equation_file=True,
        delete_tempfiles=True,
    )
    model.fit(X_train, y_train, variable_names=feature_names)

    equations = model.equations_
    if equations is None or len(equations) == 0:
        raise RuntimeError("PySR returned no equations.")

    best_score = float("-inf")
    best = None
    for _, row in equations.iterrows():
        y_pred = model.predict(X_test, index=row.name)
        if np.any(~np.isfinite(y_pred)):
            continue
        r2 = r2_score(y_test, y_pred)
        complexity = int(row["complexity"])
        score = r2 - 0.005 * complexity
        if score > best_score:
            best_score = score
            best = (row, r2, complexity)

    if best is None:
        raise RuntimeError("No finite-output equation found in Pareto front.")

    row, r2_test, complexity = best
    expr_str = str(row["sympy_format"])
    r2_train = r2_score(y_train, model.predict(X_train, index=row.name))

    return SRResult(
        expression_str=expr_str,
        sympy_expr=parse_expression(expr_str, feature_names),
        r2_train=r2_train,
        r2_test=r2_test,
        complexity=complexity,
        feature_names=feature_names,
    )