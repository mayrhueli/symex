FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY symex/ symex/

RUN pip install --no-cache-dir -e ".[api]"

HEALTHCHECK --interval=20s --timeout=5s --retries=5 --start-period=30s \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000
CMD ["uvicorn", "symex.api:app", "--host", "0.0.0.0", "--port", "8000"]
