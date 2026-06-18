"""Pydantic request/response schemas for the symex REST API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class SRFitConfig(BaseModel):
    """SR operator config — subset of DatasetSpec needed for fitting."""
    pysr_binary_ops: list[str] = ["+", "-", "*", "/"]
    pysr_unary_ops: list[str] = []
    pysr_parsimony: float = 0.0032
    pysr_maxsize: int = 20
    populations: int = 15


class FitRequest(BaseModel):
    X_train: list[list[float]]
    y_train: list[float]
    X_test: list[list[float]]
    y_test: list[float]
    feature_names: list[str]
    sr_config: SRFitConfig = SRFitConfig()
    seed: int = 0
    n_iterations: int = 40
    backend: str = "pysr"


class SRResultResponse(BaseModel):
    expression_str: str
    r2_train: float
    r2_test: float
    complexity: int
    feature_names: list[str]


class ExplainRequest(BaseModel):
    expression_str: str
    feature_names: list[str]
    domain_context: str
    X_train: list[list[float]]   # used to derive validation grid bounds
    y_train: list[float]         # used to derive adaptive tau = 0.02 * std(y)


class RefinementResponse(BaseModel):
    explanation: str
    c_star: int
    converged: bool
    latency_s: float
    delta_c0: float
    delta_c1: float
    delta_c2: float
    delta_c3: float
    delta_c4: float
