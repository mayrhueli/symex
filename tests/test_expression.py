import numpy as np
import pytest
import sympy as sp

from symex.sr.expression import adaptive_tau, evaluate_expr, parse_expression, safe_sympify

NAMES = ["age", "bmi"]


def test_feature_names_and_positions_are_the_same_symbols():
    assert safe_sympify("age + 2*bmi", NAMES) == safe_sympify("x0 + 2*x1", NAMES)


def test_unknown_symbol_is_rejected():
    assert safe_sympify("age + height", NAMES) is None


def test_unparsable_string_is_rejected():
    assert safe_sympify("age +* bmi", NAMES) is None


def test_parse_expression_falls_back_to_plain_sympify():
    assert parse_expression("height", NAMES) == sp.Symbol("height")


def test_evaluate_expr():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = evaluate_expr(safe_sympify("age * bmi + 1", NAMES), X, NAMES)
    assert y.tolist() == [3.0, 13.0]


def test_tau_is_two_percent_of_std_with_a_floor():
    y = np.arange(100, dtype=float)
    assert adaptive_tau(y) == pytest.approx(0.02 * np.std(y))
    assert adaptive_tau(np.zeros(10)) == 1e-6