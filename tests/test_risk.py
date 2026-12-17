"""Tests for Stage 6 risk scoring (src/risk.py).

Covers every playbook check rule (a firing and a non-firing case each), the
duration extractor, and the probability x severity -> level logic. A coverage
test fails if a new playbook check is added without a corresponding test.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.risk import (
    extract_durations,
    level_for_score,
    load_playbook,
    score_clause,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


@pytest.fixture(scope="module")
def cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="module")
def playbook(cfg: dict) -> dict:
    return load_playbook(ROOT / cfg["paths"]["risk_playbook_yaml"])


@pytest.fixture(scope="module")
def risk_cfg(cfg: dict) -> dict:
    return cfg["risk"]


# ---------------------------------------------------------------------------
# Duration extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,months,days",
    [
        ("a period of 24 months", [24], []),
        ("term of two (2) years", [24], []),
        ("within 30 days of notice", [], [30]),
        ("sixty (60) days prior written notice", [], [60]),
        ("3 weeks to cure", [], [21]),
        ("no duration here", [], []),
    ],
)
def test_extract_durations(text: str, months: list, days: list) -> None:
    out = extract_durations(text)
    assert out["months"] == months
    assert out["days"] == days


# ---------------------------------------------------------------------------
# Per-rule firing / non-firing cases. Keys are playbook check ids.
# ---------------------------------------------------------------------------

RULE_CASES = {
    "non_compete_over_12_months": {
        "label": "Non-Compete",
        "fires": "The Employee shall not compete for a period of 24 months.",
        "quiet": "The Employee shall not compete for a period of 6 months.",
        "expected_severity": 3,
    },
    "auto_renewal_notice_over_30_days": {
        "label": "Notice Period To Terminate Renewal",
        "fires": "renews automatically unless 60 days prior written notice is given.",
        "quiet": "renews automatically unless 15 days prior written notice is given.",
        "expected_severity": 3,
    },
    "perpetual_or_irrevocable_language": {
        "label": "Irrevocable Or Perpetual License",
        "fires": "a perpetual, worldwide license to the software.",
        "quiet": "a one-year license to the software, renewable annually.",
        "expected_severity": 3,
    },
    "exclusive_dealing_language": {
        "label": "Exclusivity",
        "fires": "Supplier grants Buyer the exclusive right to distribute.",
        "quiet": "Supplier grants Buyer a non-exclusive right to distribute.",
        "expected_severity": 3,
    },
}


def test_every_playbook_check_has_a_test(playbook: dict) -> None:
    """Fail if a playbook check id is missing from RULE_CASES."""
    playbook_ids = {
        check["id"]
        for entry in playbook["labels"].values()
        for check in (entry.get("checks") or [])
    }
    assert playbook_ids == set(RULE_CASES), (
        f"playbook checks {playbook_ids} but tested {set(RULE_CASES)}"
    )


@pytest.mark.parametrize("rule_id", list(RULE_CASES))
def test_rule_fires_and_raises_severity(
    rule_id: str, playbook: dict, risk_cfg: dict
) -> None:
    case = RULE_CASES[rule_id]
    fired = score_clause(case["label"], 0.9, case["fires"], playbook, risk_cfg)
    assert fired.rule_id == rule_id
    assert fired.severity == case["expected_severity"]


@pytest.mark.parametrize("rule_id", list(RULE_CASES))
def test_rule_does_not_fire_on_quiet_text(
    rule_id: str, playbook: dict, risk_cfg: dict
) -> None:
    case = RULE_CASES[rule_id]
    quiet = score_clause(case["label"], 0.9, case["quiet"], playbook, risk_cfg)
    assert quiet.rule_id != rule_id


# ---------------------------------------------------------------------------
# Presence-based severities and level mapping
# ---------------------------------------------------------------------------

def test_uncapped_liability_is_high(playbook: dict, risk_cfg: dict) -> None:
    r = score_clause("Uncapped Liability", 0.8, "liability is not limited", playbook, risk_cfg)
    assert r.severity == 3
    assert r.level == "high"


def test_governing_law_stays_low_even_at_high_probability(
    playbook: dict, risk_cfg: dict
) -> None:
    r = score_clause("Governing Law", 1.0, "governed by the laws of Delaware", playbook, risk_cfg)
    assert r.severity == 1
    assert r.level == "low"


def test_unknown_label_defaults_to_low(playbook: dict, risk_cfg: dict) -> None:
    r = score_clause("Document Name", 0.99, "Master Services Agreement", playbook, risk_cfg)
    assert r.in_playbook is False
    assert r.level == "low"


def test_weighted_score_is_probability_times_weight(
    playbook: dict, risk_cfg: dict
) -> None:
    r = score_clause("Cap On Liability", 0.8, "liability capped at fees paid", playbook, risk_cfg)
    assert r.severity == 2
    assert r.weighted_score == pytest.approx(0.8 * r.severity_weight)


def test_level_for_score_boundaries() -> None:
    assert level_for_score(0.5, 0.5, 0.35) == "high"
    assert level_for_score(0.49, 0.5, 0.35) == "medium"
    assert level_for_score(0.35, 0.5, 0.35) == "medium"
    assert level_for_score(0.34, 0.5, 0.35) == "low"
