import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from symex.schemas import SRFitConfig
from symex.sr.fitter import fit_sr
from symex.sr.operon_fitter import allowed_symbols

EQUATIONS = ["x0", "2*x0 + x1", "2*x0 + x1 + 0.001*x0*x1*x1", "log(x0 - 5)"]
COMPLEXITY = [1, 5, 13, 4]


class FakePySR:
    """Stands in for PySRRegressor so the selection logic runs without Julia."""

    def __init__(self, **kwargs):
        FakePySR.kwargs = kwargs

    def fit(self, X, y, **_):
        self.equations_ = pd.DataFrame({"complexity": COMPLEXITY, "sympy_format": EQUATIONS})

    def predict(self, X, index):
        x0, x1 = X[:, 0], X[:, 1]
        with np.errstate(invalid="ignore"):
            return [x0, 2 * x0 + x1, 2 * x0 + x1 + 0.001 * x0 * x1 * x1, np.log(x0 - 5)][index]


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysr", SimpleNamespace(PySRRegressor=FakePySR))
    X = np.random.default_rng(0).uniform(0, 1, (80, 2))
    y = 2 * X[:, 0] + X[:, 1]
    return X[:60], y[:60], X[60:], y[60:]


def test_settings_are_passed_to_pysr(data):
    config = SRFitConfig(
        pysr_binary_ops=["+", "*"], pysr_unary_ops=[], pysr_parsimony=0.01,
        pysr_maxsize=15, populations=20,
    )
    fit_sr(*data, config=config, feature_names=["a", "b"], seed=97, n_iterations=40)
    assert FakePySR.kwargs == {
        "binary_operators": ["+", "*"],
        "unary_operators": [],
        "parsimony": 0.01,
        "maxsize": 15,
        "populations": 20,
        "niterations": 40,
        "random_state": 97,
        "verbosity": 0,
        "parallelism": "serial",
        "temp_equation_file": True,
        "delete_tempfiles": True,
    }


def test_selection_trades_r2_against_complexity(data):
    sr = fit_sr(*data, config=SRFitConfig(), feature_names=["x0", "x1"])
    assert sr.expression_str == "2*x0 + x1"
    assert sr.complexity == 5
    assert sr.r2_test == pytest.approx(1.0)
    assert sr.r2_train == pytest.approx(1.0)


def test_unknown_backend(data):
    with pytest.raises(ValueError, match="Unknown SR backend"):
        fit_sr(*data, config=SRFitConfig(), feature_names=["x0", "x1"], backend="gplearn")


def test_operon_symbols_skip_unsupported_operators():
    config = SRFitConfig(pysr_binary_ops=["+", "*"], pysr_unary_ops=["square", "cube", "sin"])
    assert allowed_symbols(config) == "constant,variable,add,mul,square,sin"