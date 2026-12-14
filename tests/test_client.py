import pytest
import requests

from symex.llm.client import OllamaClient


class Reply:
    def raise_for_status(self):
        pass

    def json(self):
        return {"response": "  some text \n"}


def test_generate_posts_model_and_prompt(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return Reply()

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("VALIDATOR_BASE_URL", "http://validator:11434/")
    monkeypatch.setenv("VALIDATOR_MODEL", "my-validator")

    out = OllamaClient("validator").generate("hello")

    assert out.text == "some text"
    assert out.model == "my-validator"
    assert calls == [(
        "http://validator:11434/api/generate",
        {"model": "my-validator", "prompt": "hello", "stream": False},
        120,
    )]


def test_gives_up_after_max_retries(monkeypatch):
    def post(url, json, timeout):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")

    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        OllamaClient("explainer").generate("hello")