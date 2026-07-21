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
| GET | `/health` | Liveness + LLM reachability |
| POST | `/fit` | Fit SR model → Pareto selection → best expression |
| POST | `/explain` | Run ECXAI refinement loop → complexity-layered explanation |
| GET | `/docs` | OpenAPI documentation |

---

## Quick Start

**Install:**
```bash
pip install -e ".[api]"
```

**Run the API server:**
```bash
EXPLAINER_BASE_URL=http://localhost:11434 \
VALIDATOR_BASE_URL=http://localhost:11435 \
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
## SR Fitting — `sr/fitter.py`

### `fit_sr()` — unified entry point

`fit_sr()` dispatches to the chosen backend via the `backend` parameter:

```python
fit_sr(..., backend="pysr")    # default
fit_sr(..., backend="operon")  # PyOperon; lazy import — not required if unused
```

Both backends use the same Pareto-front selection criterion and return the same
`SRResult` dataclass, so the rest of the pipeline is backend-agnostic.

### `fit_pysr()`

Runs PySR with the operator set and parsimony coefficient from `SRConfig`, retains the
full Pareto front, and selects the best expression by:

```
score = R²_test − 0.005 × complexity
```

This small complexity penalty breaks R² ties in favour of simpler expressions without
discarding genuinely better ones.

**Seeding:** `sr_seed` is passed directly to PySR's `random_state`. The benchmark
pipeline derives seeds as `BASE_SEED + fit_idx * 97` so that repeated fits are
independent but reproducible.

### `fit_operon()` — `sr/operon_fitter.py`

Alternative backend using **PyOperon** (`pyoperon` package, optional dependency).
PyOperon is a C++ symbolic regression library with a scikit-learn interface; it is
generally faster than PySR for smaller datasets.

**Operator mapping:** PySR operator names (e.g. `"+"`, `"square"`) are translated to
PyOperon token names (`"add"`, `"square"`) via a static mapping in `operon_fitter.py`.
Operators with no direct PyOperon primitive (e.g. `"cube"`) are silently skipped.

**Pareto selection:** identical formula to PySR — `score = R²_test − 0.005 × complexity`.
Falls back to `model.model_` if `pareto_front_` is empty.

**Install:**
```bash
pip install pyoperon   # not included in symex base dependencies
```

### Dataset Loading

`load_dataset()` in `fitter.py` handles three sources:

| `source` value | Required config key | Loader |
|---|---|---|
| `sklearn` | `sklearn_dataset` | `sklearn.datasets.load_*` or `fetch_*` |
| `openml` | `openml_name` / `openml_id` | `sklearn.datasets.fetch_openml` |
| `synthetic` | `generator` | inline numpy generators |

**Synthetic generators:**
- `polynomial` — `y = 3x₁³ − 2x₁²x₂ + x₂² + 0.5x₃`
- `trigonometric` — `y = sin(2πx₁) + cos(πx₂) − 0.5·sin(x₁x₂)`

All sources are subsampled to `n_samples` (fixed seed 0) before the 80/20 train/test
split. Gaussian noise `noise_std` is added to the target after subsampling.
`drop_columns` columns are removed before fitting (used on COMPAS to prevent
target-leakage from `v_decile_score`, `score_text`, etc.).

### `SRResult` and `SRConfig`

`sr/expression.py` defines the `SRResult` dataclass:

```python
@dataclass
class SRResult:
    expression: str          # sympy-parseable string
    r2_test: float
    complexity: int
    pareto_front: list[dict] # [{"expression": str, "r2_test": float, "complexity": int}]
    feature_names: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
```

### Adaptive Threshold τ

```
τ = max(10⁻⁶, 0.02 × std(y_train))
```

Scales the numerical-equivalence tolerance to the target's natural magnitude.
Prevents false positives on large-valued targets (e.g. house prices) and false
negatives on normalised ones (e.g. [0, 1] outputs).
Defined in `sr/expression.py: adaptive_tau()` and used in the refinement loop.

### `safe_sympify()` and Dual Namespace

`sr/expression.py: safe_sympify(expr_str, feature_names)` builds a combined namespace
of mathematical symbols (`sin`, `cos`, `sqrt`, `exp`, `log`, `Abs`, `pi`) and feature
names as sympy `Symbol` objects. This dual namespace is required because PySR may emit
expressions mixing both (e.g. `sin(2*pi*age) + sqrt(bmi)`).

---

## Explanation refinement — `explanation/refinement_loop.py`

symex works using a **(1+1)-evolution strategy**
that anneals explanations from minimal to maximal complexity, stopping at the first
level the numerical validator accepts.

### Constants

```python
MAX_COMPLEXITY       = 4    # c0–c4 (five levels)
MAX_VALIDATOR_RETRIES = 2   # retries per complexity level before advancing
N_VALIDATION_SAMPLES = 200  # uniform grid for δ computation
```

### Algorithm

```
τ ← adaptive_tau(y_train)
validation_grid ← sample_uniform_validation_grid(X_train, N=200)
f* ← evaluate_expr(sr_expression, validation_grid, feature_names)

for c in [c0, c1, c2, c3, c4]:
    for attempt in range(MAX_VALIDATOR_RETRIES + 1):
        explanation ← explainer_llm(sr_expression, domain_context,
                                     pareto_front, complexity_level=c)
        g_str ← validator_llm(explanation)           # extract symbolic form
        ok, δ ← numerical_equivalence(g_str, f*, validation_grid, τ)
        delta_per_level[c] = δ
        if ok:
            return (explanation, c_star=c, converged=True)
    # advance to next complexity level

return (last_explanation, c_star=-1, converged=False)
```

### Complexity Levels

| Level | Prompt instruction | Expected content |
|---|---|---|
| `c0` | "Summarise in one sentence" | Dominant direction; most important feature |
| `c1` | "Describe each feature's direction" | Qualitative +/−/nonlinear per feature |
| `c2` | "Add approximate magnitudes" | Quantitative scale for each feature contribution |
| `c3` | "Describe interactions" | Named cross-feature effects and non-linearities |
| `c4` | "Reproduce the expression term-by-term" | Full symbolic fidelity including coefficients |

### Validation Grid Sampling

`sample_uniform_validation_grid(X_train, N)` samples N points uniformly within the
per-feature [min, max] range observed in the training data. This avoids extrapolation
while covering the relevant feature space.

---

## Numerical Validator — `explanation/validator.py`

### `numerical_equivalence(g_str, f_star, grid, tau)`

1. Parse `g_str` via `safe_sympify()`.
2. Lambdify the resulting sympy expression over the validation grid.
3. Compute `δ = max|g(x) − f*(x)|` over all grid points.
4. Return `(δ ≤ τ, δ)`.

Parsing failures (syntax errors, unknown symbols, division by zero) are caught and
returned as `(False, inf)`.

### `diagnose_mismatch(g_str, f_star, grid)`

Called when validation fails. Returns a structured diagnosis identifying whether the
failure is a parse error, a dimension mismatch, or a numerical divergence — used to
construct informative feedback for the next ECXAI attempt.

---

## LLM Client — `llm/client.py`

`OllamaClient` is role-aware: it reads `EXPLAINER_BASE_URL` or `VALIDATOR_BASE_URL`
depending on the role passed at construction. Both `generate()` (single-turn) and
`chat()` (multi-turn) are supported; ECXAI uses `generate()` for both the explainer
and validator prompts.

---

## `POST /fit` Schema

```json
{
  "X_train": [[...], ...],
  "y_train": [...],
  "X_test":  [[...], ...],
  "y_test":  [...],
  "feature_names": ["age", "bmi", "bp"],
  "sr_config": {
    "pysr_binary_ops": ["+", "-", "*", "/"],
    "pysr_unary_ops": ["sin", "cos", "square", "abs"],
    "pysr_parsimony": 0.0032,
    "pysr_maxsize": 20,
    "populations": 15
  },
  "run_config": {
    "sr_seed": 0,
    "n_iterations": 40,
    "backend": "pysr"
  }
}
```

Response (`SRResultResponse`):
```json
{
  "expression": "3*age - 2*bmi**2 + bp",
  "r2_test": 0.87,
  "complexity": 7,
  "pareto_front": [
    {"expression": "age", "r2_test": 0.41, "complexity": 1},
    {"expression": "age + bp", "r2_test": 0.58, "complexity": 3}
  ],
  "latency_s": 4.2
}
```

## `POST /explain` Schema

```json
{
  "expression": "3*age - 2*bmi**2 + bp",
  "feature_names": ["age", "bmi", "bp"],
  "X_train": [[...], ...],
  "y_train": [...],
  "domain_context": "Medical prediction model for diabetes progression.",
  "pareto_front": [...],
  "run_config": {
    "use_ef_validator": true,
    "use_critic": true
  }
}
```

Response (`RefinementResponse`):
```json
{
  "explanation": "The model increases linearly with age...",
  "c_star": 2,
  "converged": true,
  "delta_per_level": {
    "delta_c0": 0.31,
    "delta_c1": 0.08,
    "delta_c2": 0.009
  },
  "latency_s": 3.1
}
```

---

## Operator Restrictions

Binary and unary operators are set per dataset in `veritas/config/dataset_specs.yaml`.
The restrictions are intentional:

- **Medical / tabular datasets** (`diabetes_linear`, `california_housing`, etc.):
  only `["+", "-", "*"]` binary and `["square", "abs"]` unary — no `exp`, `log`,
  `sin`. These operators can fit numerical noise and produce expressions that are
  numerically accurate but physically meaningless.
- **Synthetic benchmarks** (`friedman1_nonlin`, `synthetic_trig`): `sin`, `cos`,
  `sqrt` enabled because the ground-truth equation contains them.
- **`friedman2_complex`**: `sqrt` enabled; `maxsize=30` and very low parsimony
  (`0.005`) to allow the nested algebraic structure.

---

## Extending symex

| Task | Where |
|---|---|
| Add a new SR backend | `sr/fitter.py: fit_sr()` — add a dispatch branch; implement `fit_<name>()` in a new `sr/<name>_fitter.py` with a lazy import |
| Add a new complexity level | `explanation/refinement_loop.py` — extend `MAX_COMPLEXITY` and the level→prompt map |
| Change Pareto selection scoring | `sr/fitter.py: _select_best()` |
| Add a new dataset source | `sr/fitter.py: load_dataset()` — add a new `elif source == "..."` branch |
| Swap LLM provider | `llm/client.py` — implement the same `generate()` / `chat()` interface |

---

## Citing

If you are using SYMEX please cite:
```
Evolving Explanations: Complexity-Adaptive Refinement of Faithful Explanations for Symbolic Regression
Elisabeth Mayrhuber, Ting Hu, and Stephan Winkler
ECXAI Workshop at PPSN 
DOI: 12.3456/cool-stuff TODO!
```