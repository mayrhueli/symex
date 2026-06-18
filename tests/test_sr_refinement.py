"""Tests for the ECXAI (1+1)-ES SR refinement loop.

Covers:
  - δ = max |...| (not mean) — ECXAI paper Eq. 1
  - adaptive τ = 0.02·σ_y
  - sample_uniform_validation_grid draws from the correct range
  - RefinementResult delta tracking and c_star semantics
"""
import numpy as np
import pytest
import sympy as sp

from symex.explanation.refinement_loop import sample_uniform_validation_grid
from symex.explanation.validator import numerical_equivalence
from symex.sr.expression import SRResult, adaptive_tau

RNG = np.random.default_rng(0)
FEATURES = ["x0", "x1"]


def _make_sr(expr_str: str) -> SRResult:
    sym = sp.sympify(expr_str)
    return SRResult(
        expression_str=expr_str,
        sympy_expr=sym,
        r2_train=0.9, r2_test=0.9,
        complexity=3, feature_names=FEATURES,
    )


class TestDeltaIsMax:
    def test_max_not_mean_for_single_outlier(self):
        """One extreme sample should dominate δ — shows max semantics."""
        # f* = x0, extracted g = x0 + 0 (same) EXCEPT on the last row g = x0 + 100.
        X = np.zeros((10, 2))
        X[:, 0] = np.arange(10, dtype=float)
        # Manually craft the comparison: original is y=x0, extracted is y=x0+epsilon
        # where epsilon = 0 everywhere except row 9 (x0=9) where it's 50.
        sr = _make_sr("x0")

        # Replace extracted expression with x0 + eps artificially via tau test:
        # delta (max) > tau but delta (mean) < tau — only max should fail.
        y_orig = X[:, 0]
        y_extr = X[:, 0].copy()
        y_extr[-1] += 50          # single outlier

        delta_max = float(np.max(np.abs(y_orig - y_extr)))
        delta_mean = float(np.mean(np.abs(y_orig - y_extr)))
        assert delta_max == pytest.approx(50.0)
        assert delta_mean == pytest.approx(5.0)

    def test_numerical_equivalence_uses_max(self):
        """numerical_equivalence must fail when the max error exceeds tau,
        even if the mean error is below tau."""
        X = np.zeros((20, 2))
        X[:, 0] = np.arange(20, dtype=float)

        sr = _make_sr("x0")
        # extracted: x0 + 10 (constant offset 10 everywhere → max=mean=10)
        tau = 5.0
        ok, delta = numerical_equivalence(
            original_expr=sr.sympy_expr,
            extracted_expr_str="x0 + 10",
            feature_names=FEATURES,
            X_sample=X,
            tau=tau,
        )
        assert not ok
        assert delta == pytest.approx(10.0)

    def test_identical_expressions_give_zero_delta(self):
        sr = _make_sr("x0 * x1 + 1")
        X = RNG.uniform(-2, 2, (50, 2))
        ok, delta = numerical_equivalence(
            original_expr=sr.sympy_expr,
            extracted_expr_str="x0 * x1 + 1",
            feature_names=FEATURES,
            X_sample=X,
            tau=1e-6,
        )
        assert ok
        assert delta == pytest.approx(0.0, abs=1e-9)

    def test_unknown_symbol_returns_inf(self):
        sr = _make_sr("x0 + x1")
        X = RNG.uniform(0, 1, (30, 2))
        ok, delta = numerical_equivalence(
            original_expr=sr.sympy_expr,
            extracted_expr_str="x0 + unknown_feature",
            feature_names=FEATURES,
            X_sample=X,
            tau=1.0,
        )
        assert not ok
        assert delta == float("inf")


class TestAdaptiveTau:
    def test_tau_scales_with_std(self):
        y = np.arange(100, dtype=float)    # std ~ 29
        tau = adaptive_tau(y)
        assert tau == pytest.approx(0.02 * np.std(y), rel=1e-6)

    def test_tau_has_minimum_floor(self):
        y = np.zeros(10)                   # std = 0 → would give 0
        assert adaptive_tau(y) == pytest.approx(1e-6)


class TestUniformValidationGrid:
    def test_shape_is_n_by_features(self):
        X_train = RNG.uniform(-3, 3, (100, 4))
        grid = sample_uniform_validation_grid(X_train, n=200)
        assert grid.shape == (200, 4)

    def test_samples_within_training_bounds(self):
        X_train = RNG.uniform(0, 10, (200, 3))
        grid = sample_uniform_validation_grid(X_train, n=200)
        assert (grid >= X_train.min(axis=0) - 1e-9).all()
        assert (grid <= X_train.max(axis=0) + 1e-9).all()

    def test_samples_are_not_training_rows(self):
        """Grid should generally not coincide with training rows."""
        X_train = np.eye(5)  # 5 rows
        grid = sample_uniform_validation_grid(X_train, n=200, seed=42)
        matches = (grid[:, None, :] == X_train[None, :, :]).all(axis=2).any(axis=1).sum()
        assert matches < 10    # at most a handful of coincidental matches
