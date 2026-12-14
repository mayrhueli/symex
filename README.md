# SYMEX
_Complexity-Adaptive Refinement of Faithful Explanations for Symbolic Regression_

<img src="docs/logo.png" class="dark-light" align="left" width="200px" style="padding: 5px 20px 10px 20px;"/>

symex fits a symbolic regression model (PySR, optionally PyOperon) and has an
LLM explain the resulting equation in plain language. Every explanation is
checked by a round trip: a second LLM (the validator) reads only the text and
writes down the formula it describes. That formula is compared numerically
with the original one on 200 uniform samples from the input box. If the
largest difference is at most `tau = max(1e-6, 0.02 * std(y_train))`, the
explanation is accepted. Otherwise the explainer is asked again at the next of
five detail levels (c0: one sentence, ... c4: term by term).

## Install

Python 3.10 or newer. PySR downloads Julia the first time it is imported.

```bash
pip install -e ".[api]"          # add ,operon for the PyOperon backend
```

The two LLMs are Ollama models built from the Modelfiles in `infra/llm/`:

```bash
ollama pull llama3
ollama create llama3-explainer -f infra/llm/explainer/Modelfile
ollama create llama3-validator -f infra/llm/validator/Modelfile
```

Or start everything in Docker (API on port 8000):

```bash
docker compose -f infra/docker-compose.yml up -d --wait
bash infra/bootstrap_models.sh
```

## Usage

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from symex.explanation.refinement_loop import refinement_loop, sample_uniform_validation_grid
from symex.llm.client import OllamaClient
from symex.schemas import SRFitConfig
from symex.sr.expression import adaptive_tau
from symex.sr.fitter import fit_sr

data = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, random_state=42)

config = SRFitConfig(pysr_binary_ops=["+", "-", "*"], pysr_parsimony=0.01, pysr_maxsize=15)
sr = fit_sr(X_train, y_train, X_test, y_test, config, list(data.feature_names), seed=0)

result = refinement_loop(
    sr_result=sr,
    domain_context="Diabetes progression one year after baseline.",
    explainer=OllamaClient("explainer"),
    validator=OllamaClient("validator"),
    tau=adaptive_tau(y_train),
    X_sample=sample_uniform_validation_grid(X_train),
)
print(sr.expression_str)
print(result.c_star, result.explanation)
```

The same two steps over REST (`uvicorn symex.api:app --port 8000`):

| Method | Path | Does |
|---|---|---|
| GET | `/health` | liveness |
| POST | `/fit` | fit an SR model, return expression, R2 and complexity |
| POST | `/explain` | run the explanation loop on an expression |

Request and response fields are in `symex/schemas.py` and under `/docs`.
In the `/explain` response a delta of `-1` means the level was not reached
and `null` means the validator could not extract a formula at that level.

## Configuration

| Variable | Default |
|---|---|
| `EXPLAINER_BASE_URL` | `http://localhost:11434` |
| `EXPLAINER_MODEL` | `llama3-explainer` |
| `VALIDATOR_BASE_URL` | `http://localhost:11435` |
| `VALIDATOR_MODEL` | `llama3-validator` |
| `LLM_TIMEOUT_SECONDS` | `120` |
| `LLM_MAX_RETRIES` | `3` |

## Tests

The tests need neither Ollama nor Julia: the LLMs and PySR are replaced by fakes.

```bash
pip install -e ".[dev]"
pytest
ruff check .
vulture
```

## Citing

If you are using SYMEX please cite:
```
@misc{mayrhuber2026evolvingexplanationscomplexityadaptiverefinement,
      title={Evolving Explanations: Complexity-Adaptive Refinement of Faithful Explanations for Symbolic Regression}, 
      author={Elisabeth Mayrhuber and Ting Hu and Stephan Winkler},
      year={2026},
      eprint={2611.02634},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.02634}, 
}
```