"""Stage 5b: Clause segmentation for ContractGuard.

Turns an :class:`~src.ingest.IngestedDocument` into a list of clauses. The
strategy follows the project spec:

1. Detect section boundaries using numbered / lettered headings ("1.", "12.3",
   "(a)", "Section 4", "ARTICLE V") and short all-uppercase heading lines.
2. Everything from one heading up to the next becomes a section.
3. Sections longer than a configured limit are further split into smaller
   clauses by sentence, so no single clause is unwieldy for the classifier.

Each emitted clause records its originating page and character offsets so the
UI can quote the exact source text with a page number.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.ingest import IngestedDocument, ingest_pdf, load_config


@dataclass
class Clause:
    """One segmented clause.

    Attributes:
        id: Stable sequential id, e.g. ``"c0007"``.
        text: The clause text (whitespace-trimmed).
        page: 1-indexed page the clause starts on.
        section_heading: The heading line the clause belongs to, or ``None`` for
            preamble text appearing before the first heading.
        start_char: Inclusive offset of the clause in the document ``full_text``.
        end_char: Exclusive offset of the clause in the document ``full_text``.
    """

    id: str
    text: str
    page: int
    section_heading: str | None
    start_char: int
    end_char: int


@dataclass
class _Line:
    """Internal: one logical line with its absolute offsets in ``full_text``."""

    text: str
    start: int
    end: int


# Leading numbering/marker token used to build a concise heading label.
_HEADING_TOKEN_RE = re.compile(
    r"^("
    r"\d+(?:\.\d+)*\.?"                       # 1  1.1  12.3  7.
    r"|\((?:[a-zA-Z]{1,3}|[ivxlcdmIVXLCDM]+|\d{1,2})\)"  # (a) (iv) (1); not (180)
    r"|(?:Section|SECTION|Sec\.)\s+\d+"       # Section 4
    r"|(?:Article|ARTICLE)\s+(?:[IVXLCDM]+|\d+)"  # ARTICLE V
    r")"
)


class Segmenter:
    """Segments an ingested document into clauses using configured rules."""

    def __init__(self, segment_cfg: dict[str, Any]) -> None:
        """Compile heading patterns and read thresholds from the config block."""
        self._heading_res = [
            re.compile(p) for p in segment_cfg["heading_patterns"]
        ]
        self._sentence_re = re.compile(segment_cfg["sentence_split_regex"])
        self._max_section_chars = int(segment_cfg["max_section_chars"])
        self._min_clause_chars = int(segment_cfg["min_clause_chars"])
        self._target_sentences = int(segment_cfg["target_sentences_per_chunk"])
        self._detect_all_caps = bool(segment_cfg["detect_all_caps_headings"])
        self._min_caps = int(segment_cfg["min_all_caps_heading_chars"])
        self._max_caps = int(segment_cfg["max_all_caps_heading_chars"])
        self._caps_ratio = float(segment_cfg["all_caps_letter_ratio"])
        self._max_heading_label = int(segment_cfg.get("max_heading_label_chars", 60))

    def is_heading(self, line: str) -> bool:
        """Return True if ``line`` looks like a section heading."""
        stripped = line.strip()
        if not stripped:
            return False
        for regex in self._heading_res:
            if regex.match(line):
                return True
        return self._is_all_caps_heading(stripped)

    def heading_label(self, line: str) -> str:
        """Return a concise section-heading label for a heading line.

        A short title is kept whole ("7. INTELLECTUAL PROPERTY", "DEFINITIONS"),
        but a long numbered clause line is reduced to just its marker ("6.2"),
        so the heading field never shows a full truncated sentence.
        """
        stripped = line.strip()
        match = _HEADING_TOKEN_RE.match(stripped)
        if not match:
            if len(stripped) <= self._max_heading_label:
                return stripped
            return stripped[: self._max_heading_label].rstrip() + "…"
        token = match.group(1).strip()
        rest = stripped[match.end():].strip()
        if not rest:
            return token
        if len(rest) <= self._max_heading_label:
            return f"{token} {rest}".strip()
        return token

    def _is_all_caps_heading(self, stripped: str) -> bool:
        """Return True for a short, mostly-uppercase line (e.g. 'DEFINITIONS')."""
        if not self._detect_all_caps:
            return False
        if not (self._min_caps <= len(stripped) <= self._max_caps):
            return False
        letters = [c for c in stripped if c.isalpha()]
        if len(letters) < self._min_caps:
            return False
        upper = sum(1 for c in letters if c.isupper())
        return (upper / len(letters)) >= self._caps_ratio

    def _split_lines(self, full_text: str) -> list[_Line]:
        """Split ``full_text`` into logical lines with absolute char offsets."""
        lines: list[_Line] = []
        cursor = 0
        for piece in full_text.split("\n"):
            start = cursor
            end = start + len(piece)
            lines.append(_Line(text=piece, start=start, end=end))
            cursor = end + 1  # account for the stripped "\n"
        return lines

    def _sentence_spans(
        self, text: str, base: int
    ) -> list[tuple[int, int]]:
        """Return absolute (start, end) spans for each sentence in ``text``."""
        spans: list[tuple[int, int]] = []
        last = 0
        for match in self._sentence_re.finditer(text):
            spans.append((base + last, base + match.end()))
            last = match.end()
        if last < len(text):
            spans.append((base + last, base + len(text)))
        return spans

    def segment(self, doc: IngestedDocument) -> list[Clause]:
        """Segment an ingested document into an ordered list of clauses."""
        lines = self._split_lines(doc.full_text)

        # Group lines into (heading, [body lines]) sections.
        sections: list[tuple[str | None, list[_Line]]] = []
        current_heading: str | None = None
        current_lines: list[_Line] = []
        for line in lines:
            if not line.text.strip():
                if current_lines:
                    current_lines.append(line)
                continue
            if self.is_heading(line.text):
                if current_lines or current_heading is not None:
                    sections.append((current_heading, current_lines))
                current_heading = self.heading_label(line.text)
                current_lines = [line]
            else:
                current_lines.append(line)
        if current_lines or current_heading is not None:
            sections.append((current_heading, current_lines))

        # Emit clauses, splitting long sections by sentence.
        raw: list[tuple[str | None, int, int]] = []  # (heading, start, end)
        for heading, sec_lines in sections:
            body_lines = [ln for ln in sec_lines if ln.text.strip()]
            if not body_lines:
                continue
            start = body_lines[0].start
            end = body_lines[-1].end
            section_text = doc.full_text[start:end]
            if len(section_text) <= self._max_section_chars:
                raw.append((heading, start, end))
                continue
            # Long section: split into sentence chunks.
            spans = self._sentence_spans(section_text, start)
            for i in range(0, len(spans), self._target_sentences):
                group = spans[i : i + self._target_sentences]
                raw.append((heading, group[0][0], group[-1][1]))

        return self._finalize(doc, raw)

    def _finalize(
        self,
        doc: IngestedDocument,
        raw: list[tuple[str | None, int, int]],
    ) -> list[Clause]:
        """Merge sub-minimum fragments, trim whitespace, assign ids and pages."""
        merged: list[tuple[str | None, int, int]] = []
        for heading, start, end in raw:
            text = doc.full_text[start:end].strip()
            if not text:
                continue
            # Merge a tiny fragment into the previous clause, but never a
            # heading line (that would pull the next section's heading into the
            # previous clause and bloat its quoted text).
            if (
                len(text) < self._min_clause_chars
                and merged
                and not self.is_heading(text)
            ):
                prev_h, prev_s, _ = merged[-1]
                merged[-1] = (prev_h, prev_s, end)
            else:
                merged.append((heading, start, end))

        clauses: list[Clause] = []
        for idx, (heading, start, end) in enumerate(merged, start=1):
            snippet = doc.full_text[start:end]
            lead = len(snippet) - len(snippet.lstrip())
            trail = len(snippet) - len(snippet.rstrip())
            adj_start = start + lead
            adj_end = end - trail
            clauses.append(
                Clause(
                    id=f"c{idx:04d}",
                    text=snippet.strip(),
                    page=doc.page_for_offset(adj_start),
                    section_heading=heading,
                    start_char=adj_start,
                    end_char=adj_end,
                )
            )
        return clauses


def segment_pdf(pdf_path: Path, config_path: Path) -> list[Clause]:
    """Convenience: ingest a PDF and segment it in one call."""
    cfg = load_config(config_path)
    doc = ingest_pdf(
        pdf_path,
        min_page_chars=int(cfg["ingest"]["min_page_chars"]),
        block_separator=str(cfg["ingest"]["block_separator"]),
    )
    return Segmenter(cfg["segment"]).segment(doc)


def clauses_to_dicts(clauses: list[Clause]) -> list[dict[str, Any]]:
    """Convert clauses to plain dicts (for JSON serialization)."""
    return [asdict(c) for c in clauses]


def main() -> None:
    """CLI entrypoint: segment a PDF and print the first clauses."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="Segment a contract PDF.")
    parser.add_argument("pdf", type=Path, help="Path to a PDF file")
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    clauses = segment_pdf(args.pdf, args.config)
    print(f"=== {Path(args.pdf).name}: {len(clauses)} clauses ===")
    for clause in clauses[: args.limit]:
        preview = clause.text[:110].replace("\n", " ")
        print(
            f"[{clause.id}] p{clause.page} "
            f"heading={clause.section_heading!r} "
            f"({clause.start_char}:{clause.end_char})\n    {preview!r}"
        )


if __name__ == "__main__":
    main()
