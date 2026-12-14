import numpy as np
import pytest
from fake_llm import FakeLLM
from fastapi.testclient import TestClient

import symex.api
from symex.sr.expression import SRResult, parse_expression

client = TestClient(symex.api.app)

X = np.random.default_rng(0).uniform(-1, 1, (40, 2))
Y = X[:, 0] - 2 * X[:, 1]
NAMES = ["a", "b"]


@pytest.fixture
def llms(monkeypatch):
    fakes = {"explainer": FakeLLM(["first", "second"]), "validator": FakeLLM([])}
    monkeypatch.setattr(symex.api, "OllamaClient", lambda role: fakes[role])
    return fakes


def explain():
    body = {
        "expression_str": "a - 2*b", "feature_names": NAMES, "domain_context": "ctx",
        "X_train": X.tolist(), "y_train": Y.tolist(),
    }
    return client.post("/explain", json=body)


def test_health():
    assert client.get("/health").json() == {"status": "ok", "service": "symex"}


def test_fit_rejects_incomplete_payload():
    assert client.post("/fit", json={"X_train": [[1, 2]]}).status_code == 422


def test_fit_passes_the_request_to_the_fitter(monkeypatch):
    seen = {}

    def fake_fit_sr(**kwargs):
        seen.update(kwargs)
        return SRResult("a - 2*b", parse_expression("a - 2*b", NAMES), 0.9, 0.8, 5, NAMES)

    monkeypatch.setattr(symex.api, "fit_sr", fake_fit_sr)
    body = {
        "X_train": X[:30].tolist(), "y_train": Y[:30].tolist(),
        "X_test": X[30:].tolist(), "y_test": Y[30:].tolist(),
        "feature_names": NAMES, "sr_config": {"pysr_maxsize": 15}, "seed": 97,
    }
    r = client.post("/fit", json=body)

    assert r.json() == {
        "expression_str": "a - 2*b", "r2_train": 0.9, "r2_test": 0.8,
        "complexity": 5, "feature_names": NAMES,
    }
    assert seen["config"].pysr_maxsize == 15
    assert (seen["seed"], seen["n_iterations"], seen["backend"]) == (97, 40, "pysr")
    assert seen["X_test"].shape == (10, 2)


def test_explain_returns_the_accepted_level(llms):
    llms["validator"].replies = ["a - 2*b"]
    data = explain().json()
    assert data["explanation"] == "first"
    assert data["c_star"] == 0
    assert data["converged"] is True
    assert data["delta_c0"] == pytest.approx(0.0)
    assert data["delta_c1"] == -1.0


def test_failed_extraction_is_sent_as_null(llms):
    llms["validator"].replies = ["EXTRACTION_FAILED", "x0 - 2*x1"]
    data = explain().json()
    assert data["c_star"] == 1
    assert data["delta_c0"] is None