"""Stage 7: LLM explanation layer for ContractGuard.

For clauses flagged high or medium risk, this asks an LLM for a short plain-
English explanation and one safer rewrite, returned as JSON.

Safety properties:
  * GUARDRAIL - the model is asked to put any verbatim quotes from the clause in
    a ``quotes`` list. Every non-trivial quote must appear in the source clause
    (whitespace-normalized, case-insensitive); otherwise the explanation is
    discarded and ``status = "unavailable"``. This blocks fabricated quotations.
  * The API key is read from an environment variable, never hardcoded.
  * Any failure (no key, network error, bad JSON, failed guardrail) degrades
    gracefully to ``status = "unavailable"`` so the pipeline still returns its
    risk results.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol

_SYSTEM_PROMPT = (
    "You are a contracts analyst helping a non-lawyer understand risky clauses. "
    "You must only use the clause text provided. Do not invent facts. If you "
    "quote the clause, quote it verbatim. Respond with a single JSON object and "
    "nothing else."
)

_USER_TEMPLATE = (
    "Clause type: {clause_type}\n"
    "Why it was flagged: {rule_message}\n"
    "Clause text:\n\"\"\"\n{clause_text}\n\"\"\"\n\n"
    "Return a JSON object with exactly these keys:\n"
    '  "explanation": a plain-English explanation at most 2 sentences,\n'
    '  "safer_rewrite": one suggested safer version of the clause,\n'
    '  "quotes": a list of verbatim phrases copied from the clause text that '
    "support your explanation (may be empty).\n"
    "Only quote text that appears exactly in the clause above."
)


class LLMClient(Protocol):
    """Minimal LLM interface so the layer is testable with a fake client."""

    def complete(self, system: str, user: str) -> str:
        """Return the model's text response for a system + user prompt."""
        ...


@dataclass
class Explanation:
    """Result of explaining one clause.

    Attributes:
        status: "ok" if a guardrail-passing explanation was produced, else
            "unavailable".
        explanation: Plain-English explanation (empty when unavailable).
        safer_rewrite: Suggested safer clause (empty when unavailable).
        quotes: Verbatim quotes the model supplied (all verified present).
        reason: Why the explanation is unavailable (empty when status == "ok").
    """

    status: str
    explanation: str = ""
    safer_rewrite: str = ""
    quotes: list[str] = None  # type: ignore[assignment]
    reason: str = ""

    def __post_init__(self) -> None:
        if self.quotes is None:
            self.quotes = []


class AnthropicClient:
    """LLMClient backed by the Anthropic Messages API.

    The API key is read from the environment variable named by ``api_key_env``.
    Constructing this raises if the key or SDK is missing; callers treat that as
    "explanations unavailable".
    """

    def __init__(
        self,
        model: str,
        max_tokens: int,
        temperature: float,
        api_key_env: str,
    ) -> None:
        import anthropic  # imported lazily so the dependency is optional

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable {api_key_env} is not set; cannot call LLM."
            )
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = int(max_tokens)
        self._temperature = float(temperature)

    def complete(self, system: str, user: str) -> str:
        """Call the Messages API and return the concatenated text content."""
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for robust quote matching."""
    return " ".join(text.lower().split())


def _extract_json(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM response.")
    return json.loads(raw[start : end + 1])


def verify_quotes(
    quotes: list[str], clause_text: str, min_quote_chars: int
) -> tuple[bool, str]:
    """Check every non-trivial quote appears verbatim in the clause.

    Returns (ok, reason). Quotes shorter than ``min_quote_chars`` are ignored
    (too short to meaningfully verify). Returns False on the first quote that is
    not found in the clause.
    """
    haystack = _normalize(clause_text)
    for quote in quotes:
        candidate = _normalize(str(quote))
        if len(candidate) < min_quote_chars:
            continue
        if candidate not in haystack:
            return False, f"Quote not found in clause: {quote!r}"
    return True, ""


def explain_clause(
    clause_text: str,
    clause_type: str,
    rule_message: str,
    client: LLMClient,
    min_quote_chars: int = 8,
) -> Explanation:
    """Explain one clause via the LLM, enforcing the quote guardrail.

    Never raises: any error becomes ``Explanation(status="unavailable", ...)``.
    """
    user_prompt = _USER_TEMPLATE.format(
        clause_type=clause_type,
        rule_message=rule_message,
        clause_text=clause_text.strip(),
    )
    try:
        raw = client.complete(_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully on any failure
        return Explanation(status="unavailable", reason=f"LLM call failed: {exc}")

    try:
        payload = _extract_json(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        return Explanation(status="unavailable", reason=f"Unparseable response: {exc}")

    explanation = str(payload.get("explanation", "")).strip()
    safer_rewrite = str(payload.get("safer_rewrite", "")).strip()
    quotes = [str(q) for q in payload.get("quotes", []) if str(q).strip()]

    if not explanation:
        return Explanation(status="unavailable", reason="Empty explanation.")

    ok, reason = verify_quotes(quotes, clause_text, min_quote_chars)
    if not ok:
        return Explanation(status="unavailable", reason=reason)

    return Explanation(
        status="ok",
        explanation=explanation,
        safer_rewrite=safer_rewrite,
        quotes=quotes,
    )


def build_client_from_config(explain_cfg: dict[str, Any]) -> LLMClient | None:
    """Construct the configured LLM client, or None if unavailable.

    Returns None (rather than raising) when the provider is unsupported, the SDK
    is missing, or the API key env var is unset - the pipeline then skips
    explanations but still returns risk results.
    """
    provider = str(explain_cfg.get("provider", "anthropic")).lower()
    if provider != "anthropic":
        return None
    try:
        return AnthropicClient(
            model=str(explain_cfg["model"]),
            max_tokens=int(explain_cfg["max_tokens"]),
            temperature=float(explain_cfg["temperature"]),
            api_key_env=str(explain_cfg["api_key_env"]),
        )
    except Exception:  # noqa: BLE001 - missing key/SDK => no explanations
        return None


def explanation_to_dict(result: Explanation) -> dict[str, Any]:
    """Convert an Explanation to a plain dict (for JSON serialization)."""
    return asdict(result)
