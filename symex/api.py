"""symex REST API — global SR fitting and ECXAI explanation.

Endpoints
---------
GET  /health          liveness probe
POST /fit             fit a SR model (PySR or PyOperon)
POST /explain         run the ECXAI (1+1)-ES refinement loop
"""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException

from symex.explanation.refinement_loop import (
    RefinementResult,
    refinement_loop,
    sample_uniform_validation_grid,
)
from symex.llm.client import OllamaClient
from symex.schemas import (
    ExplainRequest,
    FitRequest,
    RefinementResponse,
    SRFitConfig,
    SRResultResponse,
)
from symex.sr.dataset_spec import DatasetSpec
from symex.sr.expression import SRResult, adaptive_tau, safe_sympify
from symex.sr.fitter import SRBackend, fit_sr

app = FastAPI(
    title="symex — Global SR Explanation API",
    description="Symbolic regression fitting + ECXAI (1+1)-ES explanation refinement loop.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "symex"}


@app.post("/fit", response_model=SRResultResponse)
def fit_endpoint(body: FitRequest) -> SRResultResponse:
    """Fit a symbolic regression model and return the selected expression."""
    X_train = np.array(body.X_train, dtype=float)
    y_train = np.array(body.y_train, dtype=float)
    X_test  = np.array(body.X_test,  dtype=float)
    y_test  = np.array(body.y_test,  dtype=float)

    spec = _config_to_spec(body.sr_config)

    try:
        sr: SRResult = fit_sr(
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            spec=spec, feature_names=body.feature_names,
            seed=body.seed, n_iterations=body.n_iterations,
            backend=body.backend,  # type: ignore[arg-type]
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SRResultResponse(
        expression_str=sr.expression_str,
        r2_train=sr.r2_train,
        r2_test=sr.r2_test,
        complexity=sr.complexity,
        feature_names=sr.feature_names,
    )


@app.post("/explain", response_model=RefinementResponse)
def explain_endpoint(body: ExplainRequest) -> RefinementResponse:
    """Run the ECXAI refinement loop on an already-fitted SR expression."""
    X_train = np.array(body.X_train, dtype=float)
    y_train = np.array(body.y_train, dtype=float)
    tau = adaptive_tau(y_train)

    X_val = sample_uniform_validation_grid(X_train, n=200)

    # Reconstruct SRResult from the wire representation.
    import sympy as sp
    sympy_expr = safe_sympify(body.expression_str, body.feature_names)
    if sympy_expr is None:
        sympy_expr = sp.sympify(body.expression_str)

    sr = SRResult(
        expression_str=body.expression_str,
        sympy_expr=sympy_expr,
        r2_train=float("nan"),
        r2_test=float("nan"),
        complexity=0,
        feature_names=body.feature_names,
    )

    explainer = OllamaClient("explainer")
    validator = OllamaClient("validator")

    try:
        ref: RefinementResult = refinement_loop(
            sr_result=sr,
            domain_context=body.domain_context,
            explainer=explainer,
            validator=validator,
            tau=tau,
            X_sample=X_val,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return RefinementResponse(
        explanation=ref.explanation,
        c_star=ref.c_star,
        converged=ref.converged,
        latency_s=ref.latency_s,
        delta_c0=ref.delta_c0,
        delta_c1=ref.delta_c1,
        delta_c2=ref.delta_c2,
        delta_c3=ref.delta_c3,
        delta_c4=ref.delta_c4,
    )


# ── helpers ────────────────────────────────────────────────────────────────────

def _config_to_spec(cfg: SRFitConfig) -> DatasetSpec:
    """Build a minimal DatasetSpec from the wire SR config."""
    return DatasetSpec(
        name="_api",
        description="API request",
        source="synthetic",
        generator="polynomial",
        n_samples=10_000,
        domain_context="",
        pysr_binary_ops=cfg.pysr_binary_ops,
        pysr_unary_ops=cfg.pysr_unary_ops,
        pysr_parsimony=cfg.pysr_parsimony,
        pysr_maxsize=cfg.pysr_maxsize,
        populations=cfg.populations,
    )
