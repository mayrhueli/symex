from __future__ import annotations

import os
import sys

import requests

from symex.llm.client import Role, _DEFAULTS, _ENV_MAP


def check_endpoint(role: Role, timeout: int = 5) -> bool:
    url_env, _ = _ENV_MAP[role]
    default_url, _ = _DEFAULTS[role]
    base_url = os.environ.get(url_env, default_url).rstrip("/")
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def check_all(timeout: int = 5, exit_on_failure: bool = False) -> dict[Role, bool]:
    """
    Check all three Ollama containers. Prints a status line per role.
    If exit_on_failure=True and any container is unreachable, exits with code 1.
    """
    roles: list[Role] = ["explainer", "validator", "local"]
    results: dict[Role, bool] = {}

    for role in roles:
        ok = check_endpoint(role, timeout=timeout)
        results[role] = ok
        status = "OK" if ok else "UNREACHABLE"
        print(f"  [{status:^11}] {role}")

    if exit_on_failure and not all(results.values()):
        failed = [r for r, ok in results.items() if not ok]
        print(f"\nERROR: containers unreachable: {failed}", file=sys.stderr)
        print("Run: docker compose -f infra/docker-compose.yml up -d", file=sys.stderr)
        sys.exit(1)

    return results
