"""Stage 8: Streamlit UI for ContractGuard.

Upload a contract PDF, then see a risk summary (high/medium/low counts) and a
ranked list of clauses with expandable details, page numbers, the rule that
fired, the quoted source text, and (when available) an LLM explanation.

Run:
    streamlit run ui/app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Streamlit puts this script's folder (ui/) on sys.path, not the project root,
# so add the project root here to make `src` importable.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from src.pipeline import ContractGuardPipeline

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

LEVEL_STYLE = {
    "high": ("🔴", "#d13438"),
    "medium": ("🟠", "#f7a825"),
    "low": ("🟢", "#2e7d32"),
}


@st.cache_resource(show_spinner="Loading the fine-tuned model (first run only)...")
def get_pipeline() -> ContractGuardPipeline:
    """Load the pipeline once and cache it across reruns."""
    return ContractGuardPipeline(CONFIG_PATH)


def main() -> None:
    st.set_page_config(page_title="ContractGuard", page_icon="📄", layout="wide")
    st.title("📄 ContractGuard")
    st.caption(
        "Upload a contract PDF. Each clause is classified by a fine-tuned "
        "Legal-BERT model, scored against a risk playbook, and ranked by risk."
    )

    pipeline = get_pipeline()
    explanations_on = pipeline.llm_client is not None
    if not explanations_on:
        st.info(
            "LLM explanations are off (no API key set). Risk scoring still runs. "
            "Set ANTHROPIC_API_KEY to enable plain-English explanations.",
            icon="ℹ️",
        )

    uploaded = st.file_uploader("Contract PDF", type="pdf")
    if uploaded is None:
        st.stop()

    with st.spinner("Analyzing contract..."):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
            handle.write(uploaded.getvalue())
            tmp_path = Path(handle.name)
        try:
            result = pipeline.analyze(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    # Summary row.
    st.subheader(f"Summary — {result.source}")
    cols = st.columns(5)
    cols[0].metric("Pages", result.num_pages)
    cols[1].metric("Clauses", result.num_clauses)
    cols[2].metric("🔴 High", result.level_counts["high"])
    cols[3].metric("🟠 Medium", result.level_counts["medium"])
    cols[4].metric("🟢 Low", result.level_counts["low"])

    if result.scanned_pages:
        st.warning(
            f"Pages {result.scanned_pages} have little or no text and may be "
            "scanned images (no OCR applied).",
            icon="⚠️",
        )

    if not result.findings:
        st.success("No clause types were detected above threshold.")
        st.stop()

    # Level filter.
    chosen = st.multiselect(
        "Show risk levels", ["high", "medium", "low"], default=["high", "medium"]
    )
    shown = [f for f in result.findings if f.risk_level in chosen]
    st.subheader(f"Ranked clauses ({len(shown)})")

    for finding in shown:
        emoji, color = LEVEL_STYLE[finding.risk_level]
        heading = finding.section_heading or "(no heading)"
        title = (
            f"{emoji} **{finding.type}** · {finding.risk_level.upper()} · "
            f"page {finding.page} · p={finding.probability:.2f}"
        )
        with st.expander(title):
            st.markdown(
                f"<span style='color:{color};font-weight:600'>"
                f"Risk level: {finding.risk_level.upper()}</span> "
                f"(severity {finding.severity}, weighted {finding.weighted_score:.2f})",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Rule that fired:** {finding.rule_message}")
            st.markdown(f"**Section:** {heading}  \n**Page:** {finding.page}")
            st.markdown("**Quoted clause text:**")
            st.markdown(f"> {finding.quoted_text}")

            exp = finding.explanation
            if exp and exp.get("status") == "ok":
                st.markdown("**Plain-English explanation:**")
                st.write(exp["explanation"])
                if exp.get("safer_rewrite"):
                    st.markdown("**Suggested safer rewrite:**")
                    st.write(exp["safer_rewrite"])
            elif finding.risk_level in {"high", "medium"}:
                st.caption("Explanation unavailable for this clause.")


if __name__ == "__main__":
    main()
