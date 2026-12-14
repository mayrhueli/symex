from __future__ import annotations

import math

import numpy as np
from fastapi import FastAPI, HTTPException

from symex.explanation.refinement_loop import refinement_loop, sample_uniform_validation_grid
from symex.llm.client import OllamaClient
from symex.schemas import ExplainRequest, FitRequest, RefinementResponse, SRResultResponse
from symex.sr.expression import SRResult, adaptive_tau, parse_expression
from symex.sr.fitter import fit_sr

app = FastAPI(title="symex", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "symex"}


@app.post("/fit", response_model=SRResultResponse)
def fit(body: FitRequest) -> SRResultResponse:
    try:
        sr = fit_sr(
            X_train=np.array(body.X_train, dtype=float),
            y_train=np.array(body.y_train, dtype=float),
            X_test=np.array(body.X_test, dtype=float),
            y_test=np.array(body.y_test, dtype=float),
            config=body.sr_config,
            feature_names=body.feature_names,
            seed=body.seed,
            n_iterations=body.n_iterations,
            backend=body.backend,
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
def explain(body: ExplainRequest) -> RefinementResponse:
    X_train = np.array(body.X_train, dtype=float)
    y_train = np.array(body.y_train, dtype=float)

    sr = SRResult(
        expression_str=body.expression_str,
        sympy_expr=parse_expression(body.expression_str, body.feature_names),
        r2_train=float("nan"),
        r2_test=float("nan"),
        complexity=0,
        feature_names=body.feature_names,
    )

    try:
        ref = refinement_loop(
            sr_result=sr,
            domain_context=body.domain_context,
            explainer=OllamaClient("explainer"),
            validator=OllamaClient("validator"),
            tau=adaptive_tau(y_train),
            X_sample=sample_uniform_validation_grid(X_train, n=200),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # JSON has no inf: a failed extraction goes over the wire as null.
    deltas = {k: v if math.isfinite(v) else None for k, v in ref.as_delta_dict().items()}
    return RefinementResponse(
        explanation=ref.explanation,
        c_star=ref.c_star,
        converged=ref.converged,
        latency_s=ref.latency_s,
        **deltas,
    )