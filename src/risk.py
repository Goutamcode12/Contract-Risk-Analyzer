"""Stage 6: Risk scoring for ContractGuard.

Combines the classifier's probability for a clause type with a human-authored
playbook (``config/playbook.yaml``) to produce an explainable risk level.

    weighted_score = probability * severity_weight(severity)
    level          = high | medium | low   (from configured thresholds)

Severity starts at the playbook's ``base_severity`` for the clause type and may
be raised by a check that fires (e.g. "non-compete longer than 12 months"). The
rule that determined the severity is returned so the result is explainable.
"""

from __future__ import annotations

import argparse
import operator as op
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

_OPERATORS = {
    ">": op.gt,
    ">=": op.ge,
    "<": op.lt,
    "<=": op.le,
    "==": op.eq,
}

# Spelled-out numbers occasionally used for short durations.
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirty": 30, "sixty": 60, "ninety": 90,
}

_DURATION_RE = re.compile(
    r"\b(\d+|" + "|".join(_NUMBER_WORDS) + r")\b[\s)\-]*"
    r"(year|years|month|months|week|weeks|day|days)\b",
    re.IGNORECASE,
)


@dataclass
class RiskResult:
    """The risk assessment for one clause prediction.

    Attributes:
        label: Clause type as predicted by the classifier.
        probability: Model probability for that clause type (0..1).
        severity: Final severity (1=low, 2=medium, 3=high).
        severity_weight: Weight applied for ``severity`` (from config).
        weighted_score: ``probability * severity_weight``.
        level: "high", "medium", or "low".
        rule_id: Identifier of the check that set the severity, or ``None`` when
            severity came from the base presence rule.
        rule_message: Human-readable explanation of the rule that fired.
        in_playbook: Whether the clause type has a playbook entry.
    """

    label: str
    probability: float
    severity: int
    severity_weight: float
    weighted_score: float
    level: str
    rule_id: str | None
    rule_message: str
    in_playbook: bool


def load_playbook(path: Path) -> dict[str, Any]:
    """Load the YAML risk playbook."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _to_number(token: str) -> int:
    """Convert a digit string or spelled-out number word to an int."""
    token = token.lower()
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS[token]


def extract_durations(text: str) -> dict[str, list[int]]:
    """Extract durations from text, normalized to months and days.

    Years are converted to months (x12) and weeks to days (x7). Returns a dict
    with ``"months"`` and ``"days"`` lists of every duration found.
    """
    months: list[int] = []
    days: list[int] = []
    for match in _DURATION_RE.finditer(text):
        value = _to_number(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("year"):
            months.append(value * 12)
        elif unit.startswith("month"):
            months.append(value)
        elif unit.startswith("week"):
            days.append(value * 7)
        elif unit.startswith("day"):
            days.append(value)
    return {"months": months, "days": days}


def _check_fires(check: dict[str, Any], text: str) -> bool:
    """Return True if a single playbook check fires against ``text``."""
    kind = check["kind"]
    if kind == "presence":
        return True
    if kind == "regex":
        return re.search(check["pattern"], text, re.IGNORECASE) is not None
    if kind in ("duration_months", "duration_days"):
        unit = "months" if kind == "duration_months" else "days"
        values = extract_durations(text)[unit]
        if not values:
            return False
        compare = _OPERATORS[check["operator"]]
        threshold = check["threshold"]
        # Fire if the most extreme (max) duration satisfies the condition.
        return compare(max(values), threshold)
    raise ValueError(f"Unknown check kind: {kind!r}")


def level_for_score(
    weighted_score: float, high_threshold: float, medium_threshold: float
) -> str:
    """Map a weighted score to a risk level."""
    if weighted_score >= high_threshold:
        return "high"
    if weighted_score >= medium_threshold:
        return "medium"
    return "low"


def score_clause(
    label: str,
    probability: float,
    text: str,
    playbook: dict[str, Any],
    risk_cfg: dict[str, Any],
) -> RiskResult:
    """Score one clause prediction into an explainable :class:`RiskResult`."""
    labels = playbook.get("labels", {})
    entry = labels.get(label)
    in_playbook = entry is not None

    if entry is None:
        base_severity = int(playbook.get("default_base_severity", 1))
        rule_id: str | None = None
        rule_message = f"'{label}' is not in the playbook; treated as low risk."
        checks: list[dict[str, Any]] = []
    else:
        base_severity = int(entry["base_severity"])
        rule_id = None
        rule_message = f"'{label}' present (base severity {base_severity})."
        checks = entry.get("checks", []) or []

    severity = base_severity
    for check in checks:
        if _check_fires(check, text):
            check_sev = int(check["severity"])
            if check_sev > severity:
                severity = check_sev
                rule_id = check["id"]
                rule_message = check["message"]

    # severity_weights keys may be ints or str depending on YAML; normalize.
    weights = {int(k): float(v) for k, v in risk_cfg["severity_weights"].items()}
    severity_weight = weights[severity]
    weighted_score = round(probability * severity_weight, 6)
    level = level_for_score(
        weighted_score,
        float(risk_cfg["high_threshold"]),
        float(risk_cfg["medium_threshold"]),
    )

    return RiskResult(
        label=label,
        probability=round(float(probability), 6),
        severity=severity,
        severity_weight=severity_weight,
        weighted_score=weighted_score,
        level=level,
        rule_id=rule_id,
        rule_message=rule_message,
        in_playbook=in_playbook,
    )


def score_predictions(
    predictions: list[dict[str, Any]],
    playbook: dict[str, Any],
    risk_cfg: dict[str, Any],
) -> list[RiskResult]:
    """Score many predictions (each a dict with label, probability, text).

    Predictions whose probability is below ``risk.min_fire_probability`` are
    skipped (the classifier did not meaningfully predict that clause type).
    Results are returned sorted by weighted_score, highest risk first.
    """
    min_prob = float(risk_cfg.get("min_fire_probability", 0.0))
    results = [
        score_clause(
            p["label"], float(p["probability"]), p.get("text", ""), playbook, risk_cfg
        )
        for p in predictions
        if float(p["probability"]) >= min_prob
    ]
    results.sort(key=lambda r: r.weighted_score, reverse=True)
    return results


def risk_results_to_dicts(results: list[RiskResult]) -> list[dict[str, Any]]:
    """Convert RiskResults to plain dicts (for JSON serialization)."""
    return [asdict(r) for r in results]


def main() -> None:
    """CLI entrypoint: score a single (label, probability, text) example."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="Score a clause for risk.")
    parser.add_argument("label", help="Clause type label")
    parser.add_argument("probability", type=float, help="Model probability 0..1")
    parser.add_argument("text", help="Clause text")
    parser.add_argument("--config", type=Path, default=default_config)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    project_root = Path(args.config).resolve().parent
    playbook_path = project_root / cfg["paths"]["risk_playbook_yaml"]
    playbook = load_playbook(playbook_path)

    result = score_clause(args.label, args.probability, args.text, playbook, cfg["risk"])
    print(f"label        : {result.label}")
    print(f"probability  : {result.probability}")
    print(f"severity     : {result.severity} (weight {result.severity_weight})")
    print(f"weighted     : {result.weighted_score}")
    print(f"LEVEL        : {result.level.upper()}")
    print(f"rule fired   : {result.rule_id or '(base presence)'}")
    print(f"explanation  : {result.rule_message}")


if __name__ == "__main__":
    main()
