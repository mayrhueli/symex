from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Literal

import requests

Role = Literal["explainer", "validator", "local"]

_ENV_MAP: dict[Role, tuple[str, str]] = {
    "explainer": ("EXPLAINER_BASE_URL", "EXPLAINER_MODEL"),
    "validator": ("VALIDATOR_BASE_URL", "VALIDATOR_MODEL"),
    "local":     ("LOCAL_LLM_BASE_URL", "LOCAL_LLM_MODEL"),
}
_DEFAULTS: dict[Role, tuple[str, str]] = {
    "explainer": ("http://localhost:11434", "llama3-explainer"),
    "validator": ("http://localhost:11435", "llama3-validator"),
    "local":     ("http://localhost:11436", "llama3-local"),
}


@dataclass
class LLMResponse:
    text: str
    role: Role
    model: str
    latency_s: float


class OllamaClient:
    """
    Role-aware Ollama client.  Reads base URL and model name from env vars;
    falls back to localhost defaults for host-side development.
    """

    def __init__(
        self,
        role: Role,
        timeout: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.role = role
        url_env, model_env = _ENV_MAP[role]
        default_url, default_model = _DEFAULTS[role]

        self.base_url = os.environ.get(url_env, default_url).rstrip("/")
        self.model = os.environ.get(model_env, default_model)
        self.timeout = timeout or int(os.environ.get("LLM_TIMEOUT_SECONDS", "120"))
        self.max_retries = max_retries or int(os.environ.get("LLM_MAX_RETRIES", "3"))

    def generate(self, prompt: str, *, stream: bool = False) -> LLMResponse:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
        }
        url = f"{self.base_url}/api/generate"

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.monotonic()
                resp = requests.post(url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                latency = time.monotonic() - t0

                if stream:
                    text = _collect_stream(resp)
                else:
                    text = resp.json().get("response", "")

                return LLMResponse(
                    text=text.strip(),
                    role=self.role,
                    model=self.model,
                    latency_s=latency,
                )
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        raise RuntimeError(
            f"OllamaClient({self.role}) failed after {self.max_retries} attempts: {last_exc}"
        )

    def chat(self, messages: list[dict]) -> LLMResponse:
        """Thin wrapper around /api/chat for multi-turn conversations."""
        payload = {"model": self.model, "messages": messages, "stream": False}
        url = f"{self.base_url}/api/chat"

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.monotonic()
                resp = requests.post(url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                latency = time.monotonic() - t0
                text = resp.json().get("message", {}).get("content", "")
                return LLMResponse(
                    text=text.strip(),
                    role=self.role,
                    model=self.model,
                    latency_s=latency,
                )
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        raise RuntimeError(
            f"OllamaClient({self.role}) chat failed after {self.max_retries} attempts: {last_exc}"
        )


def _collect_stream(resp: requests.Response) -> str:
    parts: list[str] = []
    for line in resp.iter_lines():
        if not line:
            continue
        try:
            chunk = json.loads(line)
            parts.append(chunk.get("response", ""))
            if chunk.get("done"):
                break
        except json.JSONDecodeError:
            continue
    return "".join(parts)
