import numpy as np
import pytest
import sympy as sp
from fake_llm import FakeLLM

from symex.explanation.refinement_loop import refinement_loop, sample_uniform_validation_grid
from symex.explanation.validator import diagnose_mismatch, numerical_equivalence
from symex.sr.expression import SRResult

NAMES = ["x0", "x1"]
SR = SRResult("x0*x1 + 1", sp.sympify("x0*x1 + 1"), 0.9, 0.9, 5, NAMES)
X = np.random.default_rng(0).uniform(-2, 2, (200, 2))
TAU = 0.01


def run(validator_replies, n_explanations=5):
    explainer = FakeLLM([f"text {i}" for i in range(n_explanations)])
    validator = FakeLLM(validator_replies)
    result = refinement_loop(SR, "ctx", explainer, validator, TAU, X)
    return result, explainer, validator


def test_delta_is_the_maximum_error():
    X = np.zeros((20, 2))
    X[-1, 1] = 1.0
    ok, delta = numerical_equivalence(sp.sympify("x0"), "x0 + 10*x1", NAMES, X, tau=5.0)
    assert not ok
    assert delta == pytest.approx(10.0)


def test_identical_expression_passes():
    ok, delta = numerical_equivalence(SR.sympy_expr, "1 + x1*x0", NAMES, X, tau=1e-9)
    assert ok
    assert delta == pytest.approx(0.0, abs=1e-12)


def test_unknown_symbol_and_non_finite_values_give_inf():
    for extracted in ("x0 + other", "log(x0 - 5)"):
        ok, delta = numerical_equivalence(SR.sympy_expr, extracted, NAMES, X, TAU)
        assert not ok
        assert delta == float("inf")


def test_diagnosis_names_the_kind_of_error():
    text = diagnose_mismatch(SR.sympy_expr, sp.sympify("100*x0"), NAMES, X, delta=500.0, tau=TAU)
    assert "wrong magnitude" in text
    assert "delta=500.0000" in text


def test_validation_grid_stays_in_the_training_box():
    X_train = np.random.default_rng(1).uniform(0, 10, (50, 3))
    grid = sample_uniform_validation_grid(X_train, n=200)
    assert grid.shape == (200, 3)
    assert (grid >= X_train.min(axis=0)).all()
    assert (grid <= X_train.max(axis=0)).all()
    assert np.array_equal(grid, sample_uniform_validation_grid(X_train, n=200))


def test_accepts_at_first_level_that_matches():
    result, explainer, _ = run(["EXTRACTION_FAILED", "x0*x1 + 1"])
    assert result.converged
    assert result.c_star == 1
    assert result.explanation == "text 1"
    assert result.delta_c0 == float("inf")
    assert result.delta_c1 == pytest.approx(0.0)
    assert result.delta_c2 == -1.0
    assert "complexity level 1" in explainer.prompts[1]


def test_wrong_extraction_gets_one_correction_attempt():
    result, _, validator = run(["x0*x1", "x0*x1 + 1"])
    assert result.c_star == 0
    assert "Your previous extraction:\n  x0*x1\n" in validator.prompts[1]
    assert "exceeds tau" in validator.prompts[1]


def test_code_fences_are_stripped_from_the_first_extraction():
    result, _, _ = run(["`x0*x1 + 1`"])
    assert result.c_star == 0


def test_without_convergence_the_closest_explanation_is_returned():
    replies = []
    for offset in (5, 3, 0.5, 2, 4):
        replies += [f"x0*x1 + {offset}", f"x0*x1 + {offset}"]
    result, _, _ = run(replies)
    assert not result.converged
    assert result.c_star == -1
    assert result.explanation == "text 2"
    assert result.delta_c2 == pytest.approx(0.5)