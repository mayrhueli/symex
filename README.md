# SYMEX
_Complexity-Adaptive Refinement of Faithful Explanations for Symbolic Regression_

<img src="docs/logo.png" class="dark-light" align="left" width="200px" style="padding: 5px 20px 10px 20px;"/>

SYMEX fits SR models (PySR / PyOperon) and explains them using a provably faithful
(1+1)-ES refinement loop. A validator LLM extracts a SymPy expression from the
natural-language explanation and compares it numerically to the original model —
if they agree within tolerance τ, the explanation is accepted.

This module is self-contained. It exposes a REST API and has no runtime
dependency on simpactx or veritas.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness probe |
| POST | `/fit` | Fit a SR model; returns best expression + R² + complexity |
| POST | `/explain` | Run ECXAI (1+1)-ES refinement loop; returns explanation + c* + deltas |

Full schema: see `symex/schemas.py` or `GET /docs` (OpenAPI).

---

## Quick Start

**Install:**
```bash
pip install -e ".[api]"
```

**Run the API server:**
```bash
uvicorn symex.api:app --port 8000 --reload
```

**Build the Docker image:**
```bash
docker build -t symex-api .
docker run -p 8000:8000 \
  -e EXPLAINER_BASE_URL=http://localhost:11434 \
  -e VALIDATOR_BASE_URL=http://localhost:11435 \
  symex-api
```

**Run tests:**
```bash
pip install -e ".[dev]"
pytest
```

---

## Package Layout

```
symex/
├── sr/
│   ├── fitter.py           fit_sr() — PySR/PyOperon, Pareto selection
│   ├── expression.py       SRResult, safe_sympify(), adaptive_tau(), evaluate_expr()
│   ├── dataset_spec.py     DatasetSpec dataclass; load_dataset_specs(yaml_path)
│   └── operon_fitter.py    PyOperon backend (optional extra)
├── explanation/
│   ├── refinement_loop.py  refinement_loop(), sample_uniform_validation_grid()
│   ├── prompts.py          LLM prompt builders (domain, validator, correction)
│   └── validator.py        numerical_equivalence(); delta = max|g(x) − f*(x)|
├── llm/
│   ├── client.py           OllamaClient — role-aware (explainer / validator)
│   └── health.py           check_endpoint(role) → bool
├── schemas.py              Pydantic request/response models
└── api.py                  FastAPI application
tests/
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `EXPLAINER_BASE_URL` | `http://explainer:11434` | Ollama explainer endpoint |
| `VALIDATOR_BASE_URL` | `http://validator:11434` | Ollama validator endpoint |
| `EXPLAINER_MODEL` | `llama3-explainer` | Model name for the explainer |
| `VALIDATOR_MODEL` | `llama3-validator` | Model name for the validator |

---

## SYMEX Algorithm

The refinement loop iterates over five complexity levels (c0–c4):

| Level | Description |
|---|---|
| c0 | One-sentence trend summary |
| c1 | Feature directions (positive/negative) |
| c2 | Magnitudes and relative importance |
| c3 | Interactions and non-linearities |
| c4 | Full term-by-term analysis |

At each level the explainer LLM generates a description; the validator LLM
extracts a SymPy expression; if `max|g(x) − f*(x)| ≤ τ` on 200 uniform
validation points, the explanation is accepted and c* is recorded.

**Adaptive tolerance:** `τ = max(1e-6, 0.02 · std(y_train))`

---

## Dataset Specs (`config/dataset_specs.yaml`)

`DatasetSpec` controls which PySR operators are allowed per dataset.
Load with `symex.sr.dataset_spec.load_dataset_specs(path)`.

Five benchmark datasets ship with veritas (see `veritas/config/`):
`diabetes_linear`, `friedman1_nonlin`, `friedman2_complex`,
`synthetic_poly`, `synthetic_trig`.


## Citing

If you are using SYMEX please cite:
```
Evolving Explanations: Complexity-Adaptive Refinement of Faithful Explanations for Symbolic Regression
Elisabeth Mayrhuber, Ting Hu, and Stephan Winkler
ECXAI Workshop at PPSN 
DOI: 12.3456/cool-stuff TODO!
```