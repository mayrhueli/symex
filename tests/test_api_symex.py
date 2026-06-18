"""Smoke tests for the symex REST API (no LLM calls — /fit and /health only).

/explain is skipped here because it requires live Ollama containers.
The payload shape and schema validation are what we test.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from symex.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "service": "symex"}


def test_openapi_schema_present():
    r = client.get("/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    assert "/fit" in paths
    assert "/explain" in paths


def test_fit_bad_payload_returns_422():
    """Missing required fields → 422 Unprocessable Entity."""
    r = client.post("/fit", json={"X_train": [[1, 2]]})
    assert r.status_code == 422


@pytest.mark.parametrize("backend", ["pysr", "operon"])
def test_fit_tiny_dataset(backend):
    """Fit on a trivial 1-feature dataset; check response schema."""
    if backend == "operon":
        pytest.importorskip("pyoperon")
    else:
        # PySR requires a working Julia installation; skip if unavailable.
        try:
            import juliacall  # noqa: F401
        except Exception:
            pytest.skip("Julia / PySR not available in this environment")
    rng = np.random.default_rng(0)
    n = 60
    X = rng.uniform(0, 1, (n, 1)).tolist()
    y = (rng.uniform(0, 1, n) * 2 + 1).tolist()
    split = int(n * 0.8)

    payload = {
        "X_train": X[:split], "y_train": y[:split],
        "X_test":  X[split:], "y_test":  y[split:],
        "feature_names": ["x0"],
        "sr_config": {
            "pysr_binary_ops": ["+", "-", "*"],
            "pysr_unary_ops": [],
            "pysr_parsimony": 0.005,
            "pysr_maxsize": 10,
            "populations": 5,
        },
        "seed": 0,
        "n_iterations": 3,
        "backend": backend,
    }
    r = client.post("/fit", json=payload, timeout=120)
    assert r.status_code == 200, r.text
    data = r.json()
    assert "expression_str" in data
    assert -0.5 <= data["r2_test"] <= 1.0
    assert data["feature_names"] == ["x0"]
