from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from symex.explanation.prompts import (
    build_domain_explainer_prompt,
    build_validator_correction_prompt,
    build_validator_prompt,
)
from symex.explanation.validator import diagnose_mismatch, numerical_equivalence
from symex.sr.expression import SRResult, safe_sympify

MAX_COMPLEXITY = 4
MAX_VALIDATOR_RETRIES = 2
N_VALIDATION_SAMPLES = 200


def sample_uniform_validation_grid(
    X_train: np.ndarray, n: int = N_VALIDATION_SAMPLES, seed: int = 0
) -> np.ndarray:
    """n uniform draws from the per-feature [min, max] box of X_train.

    Uniform samples, not training rows, so delta is not biased toward the
    training distribution.
    """
    rng = np.random.default_rng(seed)
    lo = X_train.min(axis=0)
    hi = X_train.max(axis=0)
    return lo + rng.random((n, X_train.shape[1])) * (hi - lo)


@dataclass
class RefinementResult:
    explanation: str
    c_star: int
    converged: bool
    latency_s: float
    # -1: level not reached. inf: extraction failed at that level.
    delta_c0: float = -1.0
    delta_c1: float = -1.0
    delta_c2: float = -1.0
    delta_c3: float = -1.0
    delta_c4: float = -1.0

    def as_delta_dict(self) -> dict[str, float]:
        return {f"delta_c{i}": getattr(self, f"delta_c{i}") for i in range(5)}


def refinement_loop(
    sr_result: SRResult,
    domain_context: str,
    explainer,
    validator,
    tau: float,
    X_sample: np.ndarray,
    max_complexity: int = MAX_COMPLEXITY,
) -> RefinementResult:
    """(1+1)-ES over the complexity levels c0..c_max.

    Returns the first explanation whose extracted expression matches the SR
    model within tau. If no level passes, returns the explanation with the
    smallest delta and c_star = -1. explainer and validator need a
    generate(prompt) method returning an object with .text.
    """
    t0 = time.monotonic()
    result = RefinementResult(explanation="", c_star=-1, converged=False, latency_s=0.0)
    best_explanation = ""
    best_delta = float("inf")

    for c in range(max_complexity + 1):
        explanation, delta = explain_and_validate(
            sr_result, domain_context, c, explainer, validator, tau, X_sample
        )
        setattr(result, f"delta_c{c}", delta)

        if delta < best_delta:
            best_delta = delta
            best_explanation = explanation

        if delta <= tau:
            result.explanation = explanation
            result.c_star = c
            result.converged = True
            result.latency_s = time.monotonic() - t0
            return result

    result.explanation = best_explanation
    result.latency_s = time.monotonic() - t0
    return result


def explain_and_validate(
    sr_result: SRResult,
    domain_context: str,
    complexity_level: int,
    explainer,
    validator,
    tau: float,
    X_sample: np.ndarray,
) -> tuple[str, float]:
    """One explanation at complexity_level, validated with up to
    MAX_VALIDATOR_RETRIES extraction attempts. Returns (explanation, delta)."""
    names = sr_result.feature_names
    prompt = build_domain_explainer_prompt(
        sr_result.expression_str, names, domain_context, complexity_level
    )
    explanation = explainer.generate(prompt).text

    raw = validator.generate(build_validator_prompt(explanation, names)).text.strip()
    extracted_str = raw.strip("`").strip()  # drop accidental markdown code fences

    if extracted_str == "EXTRACTION_FAILED":
        return explanation, float("inf")

    equivalent, delta = numerical_equivalence(
        sr_result.sympy_expr, extracted_str, names, X_sample, tau
    )
    if equivalent:
        return explanation, delta

    for _ in range(MAX_VALIDATOR_RETRIES - 1):
        extracted_sym = safe_sympify(extracted_str, names)
        if extracted_sym is not None:
            issue = diagnose_mismatch(
                sr_result.sympy_expr, extracted_sym, names, X_sample, delta, tau
            )
        else:
            issue = f"The extracted expression '{extracted_str}' could not be parsed."

        correction_prompt = build_validator_correction_prompt(explanation, extracted_str, issue)
        extracted_str = validator.generate(correction_prompt).text.strip()

        if extracted_str == "EXTRACTION_FAILED":
            return explanation, float("inf")

        equivalent, delta = numerical_equivalence(
            sr_result.sympy_expr, extracted_str, names, X_sample, tau
        )
        if equivalent:
            return explanation, delta

    return explanation, delta