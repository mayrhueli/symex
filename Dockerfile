FROM python:3.11-slim

WORKDIR /app

# git is kept from the original image; PySR installs Julia on the first fit
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY symex/ symex/
RUN pip install --no-cache-dir ".[api]"

ENV JULIA_NUM_THREADS=1
HEALTHCHECK --interval=20s --timeout=5s --retries=5 --start-period=30s \
    CMD python -c "import urllib.request as r; r.urlopen('http://localhost:8000/health')"

EXPOSE 8000
CMD ["uvicorn", "symex.api:app", "--host", "0.0.0.0", "--port", "8000"]