"""End-to-end ContractGuard pipeline.

Runs every stage on a contract PDF and returns a ranked list of risky clauses:

    PDF -> ingest -> segment -> classify -> risk score -> (LLM explain)

The LLM explanation step is best-effort: if no API key is configured or a call
fails, the clause's explanation is marked unavailable and the risk results are
still returned (the explanation layer never breaks the pipeline).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.explain import LLMClient, build_client_from_config, explain_clause
from src.ingest import ingest_pdf, load_config
from src.predict import ClauseClassifier
from src.risk import load_playbook, score_clause
from src.segment import Segmenter


@dataclass
class Finding:
    """One (clause, predicted clause-type) risk finding."""

    clause_id: str
    page: int
    section_heading: str | None
    type: str
    probability: float
    risk_level: str
    severity: int
    weighted_score: float
    rule_id: str | None
    rule_message: str
    quoted_text: str
    explanation: dict[str, Any] | None = None


@dataclass
class AnalysisResult:
    """The full analysis of one contract."""

    source: str
    num_pages: int
    scanned_pages: list[int]
    num_clauses: int
    level_counts: dict[str, int]
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain JSON-ready dicts."""
        return {
            "source": self.source,
            "num_pages": self.num_pages,
            "scanned_pages": self.scanned_pages,
            "num_clauses": self.num_clauses,
            "level_counts": self.level_counts,
            "findings": [asdict(f) for f in self.findings],
        }


class ContractGuardPipeline:
    """Loads the model + playbook once and analyzes many PDFs."""

    def __init__(
        self,
        config_path: Path,
        model_key: str | None = None,
        llm_client: LLMClient | None = None,
        enable_explanations: bool = True,
    ) -> None:
        """Load config, classifier, playbook and (optionally) an LLM client."""
        self.cfg = load_config(config_path)
        self.config_path = Path(config_path)
        self.none_label = str(self.cfg["data_prep"]["none_label"])
        self.segmenter = Segmenter(self.cfg["segment"])
        self.classifier = ClauseClassifier.from_config(config_path, model_key=model_key)
        self.playbook = load_playbook(Path(self.cfg["resolved_paths"]["risk_playbook_yaml"]))
        self.risk_cfg = self.cfg["risk"]
        self.explain_cfg = self.cfg["explain"]
        self.levels_to_explain = set(self.explain_cfg["levels_to_explain"])

        self.enable_explanations = enable_explanations
        self.llm_client = llm_client
        if enable_explanations and llm_client is None:
            self.llm_client = build_client_from_config(self.explain_cfg)

    def analyze(
        self,
        pdf_path: Path,
        progress: Callable[[str, float], None] | None = None,
    ) -> AnalysisResult:
        """Analyze one PDF and return ranked findings.

        Args:
            pdf_path: The contract PDF.
            progress: Optional callback ``(stage_message, fraction_done)`` so a UI
                can show a progress bar.
        """
        report = progress or (lambda _message, _fraction: None)
        ingest_cfg = self.cfg["ingest"]
        report("Reading document", 0.05)
        doc = ingest_pdf(
            pdf_path,
            min_page_chars=int(ingest_cfg["min_page_chars"]),
            block_separator=str(ingest_cfg["block_separator"]),
            emit_warnings=False,
        )
        report("Segmenting clauses", 0.15)
        clauses = self.segmenter.segment(doc)
        report(f"Classifying {len(clauses)} clauses", 0.25)
        predictions = self.classifier.predict([c.text for c in clauses])
        report("Scoring risk", 0.6)

        findings: list[Finding] = []
        for clause, pred in zip(clauses, predictions):
            for label, probability in pred.labels:
                if label == self.none_label:
                    continue
                risk = score_clause(
                    label, probability, clause.text, self.playbook, self.risk_cfg
                )
                findings.append(
                    Finding(
                        clause_id=clause.id,
                        page=clause.page,
                        section_heading=clause.section_heading,
                        type=label,
                        probability=risk.probability,
                        risk_level=risk.level,
                        severity=risk.severity,
                        weighted_score=risk.weighted_score,
                        rule_id=risk.rule_id,
                        rule_message=risk.rule_message,
                        quoted_text=clause.text,
                    )
                )

        findings.sort(key=lambda f: f.weighted_score, reverse=True)
        self._attach_explanations(findings, report)
        report("Done", 1.0)

        counts = Counter(f.risk_level for f in findings)
        return AnalysisResult(
            source=Path(pdf_path).name,
            num_pages=doc.num_pages,
            scanned_pages=doc.scanned_pages,
            num_clauses=len(clauses),
            level_counts={lvl: counts.get(lvl, 0) for lvl in ("high", "medium", "low")},
            findings=findings,
        )

    def _attach_explanations(
        self,
        findings: list[Finding],
        report: Callable[[str, float], None] = lambda _m, _f: None,
    ) -> None:
        """Attach LLM explanations to high/medium findings, best-effort."""
        if not self.enable_explanations or self.llm_client is None:
            return
        min_quote_chars = int(self.explain_cfg["min_quote_chars"])
        perspective = str(self.explain_cfg.get("review_perspective", "the party reviewing this contract"))
        max_retries = int(self.explain_cfg.get("max_retries", 1))
        targets = [f for f in findings if f.risk_level in self.levels_to_explain]
        for done, finding in enumerate(targets):
            report(
                f"Writing assessment {done + 1} of {len(targets)}",
                0.65 + 0.35 * done / max(1, len(targets)),
            )
            result = explain_clause(
                clause_text=finding.quoted_text,
                clause_type=finding.type,
                rule_message=finding.rule_message,
                client=self.llm_client,
                min_quote_chars=min_quote_chars,
                review_perspective=perspective,
                max_retries=max_retries,
            )
            finding.explanation = asdict(result)


def main() -> None:
    """CLI: analyze a PDF and print a ranked risk summary as JSON."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="Analyze a contract PDF.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--model", default=None, help="legal_bert | deberta")
    parser.add_argument("--no-explain", action="store_true", help="Skip LLM layer")
    parser.add_argument("--json", action="store_true", help="Print full JSON")
    args = parser.parse_args()

    pipeline = ContractGuardPipeline(
        args.config, model_key=args.model, enable_explanations=not args.no_explain
    )
    result = pipeline.analyze(args.pdf)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return

    print(f"=== {result.source} ===")
    print(f"Pages: {result.num_pages} | Clauses: {result.num_clauses} | "
          f"Scanned: {result.scanned_pages or 'none'}")
    print(f"Risk: {result.level_counts}")
    print("\nTop findings:")
    for finding in result.findings[:15]:
        print(f"  [{finding.risk_level.upper():6}] {finding.type} "
              f"(p{finding.page}, prob {finding.probability:.2f}) - {finding.rule_message}")


if __name__ == "__main__":
    main()
