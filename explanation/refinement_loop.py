from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from explanation.prompts import (
    build_domain_explainer_prompt,
    build_validator_correction_prompt,
    build_validator_prompt,
)
from explanation.validator import diagnose_mismatch, numerical_equivalence
from llm.client import OllamaClient
from sr.expression import SRResult, safe_sympify

# Maximum complexity level in the (1+1)-ES loop.
MAX_COMPLEXITY = 4
# Maximum validator retry attempts per complexity level (ECXAI paper: R=2).
MAX_VALIDATOR_RETRIES = 2
# Paper: validate on 200 uniformly distributed samples from the input space.
N_VALIDATION_SAMPLES = 200


def sample_uniform_validation_grid(X_train: np.ndarray, n: int = N_VALIDATION_SAMPLES,
                                   seed: int = 0) -> np.ndarray:
    """Draw n points uniformly from the per-feature [min, max] box of X_train.

    Using uniform samples (not a subset of training rows) matches the paper:
    δ = max_{x∈X} |g(x) − f*(x)| where X is the full input domain, approximated
    by 200 uniform draws.  This avoids bias toward the training distribution.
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
    # delta per complexity level; -1 means level was not reached or extraction failed.
    delta_c0: float = -1.0
    delta_c1: float = -1.0
    delta_c2: float = -1.0
    delta_c3: float = -1.0
    delta_c4: float = -1.0

    def set_delta(self, level: int, value: float) -> None:
        setattr(self, f"delta_c{level}", value)

    def as_delta_dict(self) -> dict[str, float]:
        return {f"delta_c{i}": getattr(self, f"delta_c{i}") for i in range(5)}


def refinement_loop(
    sr_result: SRResult,
    domain_context: str,
    explainer: OllamaClient,
    validator: OllamaClient,
    tau: float,
    X_sample: np.ndarray,
    max_complexity: int = MAX_COMPLEXITY,
) -> RefinementResult:
    """
    (1+1)-ES over discrete complexity space c0..c_max.

    At each level:
      1. Ask explainer LLM to explain the equation at complexity c.
      2. Ask validator LLM to extract a SymPy expression from the explanation.
      3. Numerically compare extracted vs original (delta <= tau = success).
      4. On failure, send a correction prompt (up to MAX_VALIDATOR_RETRIES).
      5. If still failing, increment c and retry.

    Returns a RefinementResult with the first explanation that achieves
    delta <= tau, or the best explanation found if convergence fails.
    """
    t0 = time.monotonic()
    result = RefinementResult(
        explanation="", c_star=-1, converged=False, latency_s=0.0
    )
    best_explanation = ""
    best_delta = float("inf")

    for c in range(max_complexity + 1):
        explanation, delta, extracted_str = _explain_and_validate_with_retry(
            sr_result=sr_result,
            domain_context=domain_context,
            complexity_level=c,
            explainer=explainer,
            validator=validator,
            tau=tau,
            X_sample=X_sample,
        )
        result.set_delta(c, delta)

        if delta < best_delta:
            best_delta = delta
            best_explanation = explanation

        if delta <= tau:
            result.explanation = explanation
            result.c_star = c
            result.converged = True
            result.latency_s = time.monotonic() - t0
            return result

    # Did not converge — return best found.
    result.explanation = best_explanation
    result.c_star = -1
    result.converged = False
    result.latency_s = time.monotonic() - t0
    return result


def _explain_and_validate_with_retry(
    sr_result: SRResult,
    domain_context: str,
    complexity_level: int,
    explainer: OllamaClient,
    validator: OllamaClient,
    tau: float,
    X_sample: np.ndarray,
) -> tuple[str, float, str]:
    """
    Generate one explanation at complexity_level, then validate with up to
    MAX_VALIDATOR_RETRIES correction attempts.

    Returns (explanation, delta, extracted_expr_str).
    delta = inf if all attempts failed.
    """
    prompt = build_domain_explainer_prompt(
        expr_str=sr_result.expression_str,
        feature_names=sr_result.feature_names,
        domain_context=domain_context,
        complexity_level=complexity_level,
    )
    explanation = explainer.generate(prompt).text

    extracted_str = _extract_expression(
        validator=validator,
        sr_result=sr_result,
        explanation=explanation,
    )

    if extracted_str == "EXTRACTION_FAILED":
        return explanation, float("inf"), extracted_str

    equivalent, delta = numerical_equivalence(
        original_expr=sr_result.sympy_expr,
        extracted_expr_str=extracted_str,
        feature_names=sr_result.feature_names,
        X_sample=X_sample,
        tau=tau,
    )
    if equivalent:
        return explanation, delta, extracted_str

    # Retry loop with correction prompt.
    for _ in range(MAX_VALIDATOR_RETRIES - 1):
        extracted_sym = safe_sympify(extracted_str, sr_result.feature_names)
        if extracted_sym is not None:
            issue = diagnose_mismatch(
                original_expr=sr_result.sympy_expr,
                extracted_expr=extracted_sym,
                feature_names=sr_result.feature_names,
                X_sample=X_sample,
                delta=delta,
                tau=tau,
            )
        else:
            issue = f"The extracted expression '{extracted_str}' could not be parsed."

        correction_prompt = build_validator_correction_prompt(
            expr_str=sr_result.expression_str,
            explanation=explanation,
            extracted_expr_str=extracted_str,
            issue=issue,
        )
        extracted_str = validator.generate(correction_prompt).text.strip()

        if extracted_str == "EXTRACTION_FAILED":
            return explanation, float("inf"), extracted_str

        equivalent, delta = numerical_equivalence(
            original_expr=sr_result.sympy_expr,
            extracted_expr_str=extracted_str,
            feature_names=sr_result.feature_names,
            X_sample=X_sample,
            tau=tau,
        )
        if equivalent:
            return explanation, delta, extracted_str

    return explanation, delta, extracted_str


def _extract_expression(
    validator: OllamaClient,
    sr_result: SRResult,
    explanation: str,
) -> str:
    prompt = build_validator_prompt(
        expr_str=sr_result.expression_str,
        explanation=explanation,
        feature_names=sr_result.feature_names,
    )
    raw = validator.generate(prompt).text.strip()
    # Strip any accidental markdown code fences.
    raw = raw.strip("`").strip()
    return raw
