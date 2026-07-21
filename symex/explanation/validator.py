from __future__ import annotations

import numpy as np

from symex.sr.expression import evaluate_expr, safe_sympify


def numerical_equivalence(
    original_expr,
    extracted_expr_str: str,
    feature_names: list[str],
    X_sample: np.ndarray,
    tau: float,
) -> tuple[bool, float]:
    """
    Numerically compare the original SymPy expression against the expression
    extracted from a natural-language explanation.

    δ(g, f*) = max_{x∈X} |g(x) − f*(x)|   (ECXAI paper Eq. 1)

    Faithful iff δ ≤ τ.  Returns (equivalent, delta).
    delta = inf when extraction fails or produces non-finite values.
    """
    extracted = safe_sympify(extracted_expr_str, feature_names)
    if extracted is None:
        return False, float("inf")

    try:
        y_original = evaluate_expr(original_expr, X_sample, feature_names)
        y_extracted = evaluate_expr(extracted, X_sample, feature_names)
    except Exception:
        return False, float("inf")

    if not np.all(np.isfinite(y_original)) or not np.all(np.isfinite(y_extracted)):
        return False, float("inf")

    # Paper: max absolute discrepancy (not mean) — tighter faithfulness criterion.
    delta = float(np.max(np.abs(y_original - y_extracted)))
    return delta <= tau, delta


def diagnose_mismatch(
    original_expr,
    extracted_expr,
    feature_names: list[str],
    X_sample: np.ndarray,
    delta: float,
    tau: float,
) -> str:
    """
    Produce a human-readable diagnosis string to include in the correction prompt.
    Helps the validator LLM understand WHY its extraction was wrong.
    """
    try:
        y_orig = evaluate_expr(original_expr, X_sample, feature_names)
        y_extr = evaluate_expr(extracted_expr, X_sample, feature_names)
    except Exception:
        return f"The extracted expression could not be evaluated (delta=inf, tau={tau:.6f})."

    scale_orig = float(np.std(y_orig)) or 1.0
    relative_error = delta / scale_orig

    if relative_error > 5:
        kind = "wrong magnitude — the extracted expression is off by more than 5x the target scale"
    elif relative_error > 0.5:
        kind = "wrong coefficients — the extracted expression has the right structure but wrong numeric values"
    else:
        kind = "missing or extra terms — the extracted expression is close but not matching"

    return (
        f"delta={delta:.4f} exceeds tau={tau:.6f} ({kind}). "
        f"Original scale (std): {scale_orig:.4f}. "
        "Please correct the extracted expression."
    )
