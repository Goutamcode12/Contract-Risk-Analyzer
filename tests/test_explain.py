"""Tests for Stage 7 LLM explanation layer (src/explain.py).

All tests are offline: a fake LLM client returns canned responses so the
guardrail and graceful-degradation behaviour can be verified deterministically.
"""

from __future__ import annotations

import json

from src.explain import (
    Explanation,
    OllamaClient,
    build_client_from_config,
    explain_clause,
    verify_quotes,
)

CLAUSE = (
    "The Employee shall not compete with the Company for a period of "
    "twenty-four (24) months following termination of employment."
)


class FakeClient:
    """LLMClient stub that returns a fixed string or raises."""

    def __init__(self, response: str | None = None, error: Exception | None = None):
        self._response = response
        self._error = error

    def complete(self, system: str, user: str) -> str:
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response


def test_valid_response_passes_guardrail() -> None:
    body = json.dumps(
        {
            "explanation": "This stops the employee competing for two years.",
            "safer_rewrite": "Limit the non-compete to 12 months.",
            "quotes": ["twenty-four (24) months"],
        }
    )
    result = explain_clause(CLAUSE, "Non-Compete", "Duration exceeds 12 months.", FakeClient(body))
    assert result.status == "ok"
    assert result.explanation
    assert result.quotes == ["twenty-four (24) months"]


def test_fabricated_quote_is_rejected() -> None:
    """A quote not present in the clause must void the explanation."""
    body = json.dumps(
        {
            "explanation": "The clause also waives all severance pay.",
            "safer_rewrite": "Remove the waiver.",
            "quotes": ["employee waives all severance pay"],  # not in CLAUSE
        }
    )
    result = explain_clause(CLAUSE, "Non-Compete", "flagged", FakeClient(body))
    assert result.status == "unavailable"
    assert "not found" in result.reason.lower()


def test_llm_error_degrades_gracefully() -> None:
    result = explain_clause(
        CLAUSE, "Non-Compete", "flagged", FakeClient(error=RuntimeError("timeout"))
    )
    assert result.status == "unavailable"
    assert "failed" in result.reason.lower()


def test_unparseable_response_degrades_gracefully() -> None:
    result = explain_clause(CLAUSE, "Non-Compete", "flagged", FakeClient("not json at all"))
    assert result.status == "unavailable"


def test_response_wrapped_in_prose_is_still_parsed() -> None:
    body = (
        "Here is the JSON you asked for:\n"
        + json.dumps({"explanation": "Two-year non-compete.", "safer_rewrite": "12 months.", "quotes": []})
        + "\nHope that helps!"
    )
    result = explain_clause(CLAUSE, "Non-Compete", "flagged", FakeClient(body))
    assert result.status == "ok"


def test_short_quotes_are_ignored_by_guardrail() -> None:
    ok, reason = verify_quotes(["xyz"], CLAUSE, min_quote_chars=8)
    assert ok is True and reason == ""


def test_quote_matching_is_whitespace_and_case_insensitive() -> None:
    ok, _ = verify_quotes(["TWENTY-FOUR   (24)  MONTHS"], CLAUSE, min_quote_chars=8)
    assert ok is True


def test_build_client_returns_none_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("CONTRACTGUARD_TEST_KEY", raising=False)
    cfg = {
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "max_tokens": 600,
        "temperature": 0.0,
        "api_key_env": "CONTRACTGUARD_TEST_KEY",
    }
    assert build_client_from_config(cfg) is None


def test_build_client_returns_none_for_unknown_provider() -> None:
    assert build_client_from_config({"provider": "acme-llm"}) is None


def test_explanation_defaults_quotes_to_list() -> None:
    assert Explanation(status="unavailable").quotes == []


class _FakeHTTPResponse:
    """Context-manager stand-in for urllib's response object."""

    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        return self._data


def test_ollama_client_parses_chat_response(monkeypatch) -> None:
    """OllamaClient.complete returns the assistant message content."""
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {"message": {"role": "assistant", "content": '{"explanation":"ok"}'}}
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaClient(model="llama3.2:3b", host="http://localhost:11434")
    out = client.complete("sys", "user")

    assert out == '{"explanation":"ok"}'
    assert captured["url"].endswith("/api/chat")
    assert captured["body"]["model"] == "llama3.2:3b"
    assert captured["body"]["format"] == "json"
    assert captured["body"]["stream"] is False


def test_ollama_end_to_end_with_guardrail(monkeypatch) -> None:
    """A full explain_clause call over a faked Ollama endpoint passes guardrail."""
    body = json.dumps(
        {
            "explanation": "Two-year non-compete restricts the employee.",
            "safer_rewrite": "Shorten to 12 months.",
            "quotes": ["twenty-four (24) months"],
        }
    )

    def fake_urlopen(request, timeout=0):
        return _FakeHTTPResponse({"message": {"content": body}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaClient(model="llama3.2:3b")
    result = explain_clause(CLAUSE, "Non-Compete", "flagged", client)
    assert result.status == "ok"
    assert result.quotes == ["twenty-four (24) months"]


def test_build_client_returns_none_when_ollama_unreachable() -> None:
    """Unreachable Ollama server => no client (explanations stay off)."""
    cfg = {
        "provider": "ollama",
        "ollama_model": "llama3.2:3b",
        "ollama_host": "http://localhost:59999",  # nothing listening here
        "max_tokens": 600,
        "temperature": 0.0,
    }
    assert build_client_from_config(cfg) is None
