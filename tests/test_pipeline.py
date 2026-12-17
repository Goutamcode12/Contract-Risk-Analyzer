"""Tests for the end-to-end pipeline (src/pipeline.py).

Loads the real fine-tuned checkpoint, so the whole module is skipped when the
checkpoint is not present (e.g. CI without the gitignored model files).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tests._pdf_utils import make_pdf

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as _h:
    _CFG = yaml.safe_load(_h)
_ACTIVE = _CFG["training"]["active_model"]
_CKPT = ROOT / _CFG["paths"][f"{_ACTIVE}_dir"]

pytestmark = pytest.mark.skipif(
    not (_CKPT / "thresholds.json").exists(),
    reason=f"Model checkpoint not present at {_CKPT}; skipping end-to-end test.",
)


@pytest.fixture(scope="module")
def pipeline():
    from src.pipeline import ContractGuardPipeline

    return ContractGuardPipeline(CONFIG_PATH, enable_explanations=False)


def test_analyze_small_contract(pipeline, tmp_path: Path) -> None:
    text = (
        "NON-COMPETE\n"
        "The Employee shall not compete with the Company for a period of "
        "twenty-four (24) months following termination.\n"
        "GOVERNING LAW\n"
        "This Agreement is governed by the laws of the State of New York."
    )
    pdf = make_pdf([text], tmp_path / "mini.pdf")
    result = pipeline.analyze(pdf)

    assert result.num_clauses >= 1
    assert set(result.level_counts) == {"high", "medium", "low"}
    for finding in result.findings:
        assert finding.risk_level in {"high", "medium", "low"}
        assert finding.quoted_text
        assert 1 <= finding.page <= result.num_pages
    # Result must be JSON-serializable for the API.
    json.dumps(result.to_dict())


def test_explanations_absent_when_disabled(pipeline, tmp_path: Path) -> None:
    pdf = make_pdf(
        ["1. Term\nThis agreement renews automatically unless 60 days notice is given."],
        tmp_path / "t.pdf",
    )
    result = pipeline.analyze(pdf)
    assert all(f.explanation is None for f in result.findings)
