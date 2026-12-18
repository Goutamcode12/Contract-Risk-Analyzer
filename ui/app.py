"""Stage 8: Streamlit UI for ContractGuard.

Upload a contract PDF and review a ranked list of risky clauses: risk level,
clause type, section, page, model confidence, why it was flagged, the quoted
clause text and (when an LLM is available) a plain-English assessment with a
suggested revision.

Run:
    streamlit run ui/app.py
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import inspect
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

# Streamlit puts this script's folder (ui/) on sys.path, not the project root,
# so add the project root here to make `src` importable.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from src.pipeline import AnalysisResult, ContractGuardPipeline, Finding

CONFIG_PATH = _PROJECT_ROOT / "config.yaml"

LEVELS: dict[str, dict[str, str]] = {
    "high": {"label": "High", "fg": "#B42318", "bg": "#FEF3F2", "line": "#F04438"},
    "medium": {"label": "Medium", "fg": "#B54708", "bg": "#FFFAEB", "line": "#F79009"},
    "low": {"label": "Low", "fg": "#067647", "bg": "#ECFDF3", "line": "#17B26A"},
}
FILTERS = ["All", "High", "Medium", "Low"]

_LOGO_SVG = (
    '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" '
    'xmlns="http://www.w3.org/2000/svg"><rect width="36" height="36" rx="8" fill="#1E3A5F"/>'
    '<path d="M18 8l8 3v6c0 5-3.4 8.6-8 10-4.6-1.4-8-5-8-10v-6l8-3z" stroke="#fff" '
    'stroke-width="1.8" stroke-linejoin="round"/><path d="M14.5 18l2.5 2.5 4.5-5" '
    'stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
# st.html sanitizes inline <svg>, so ship the logo as an <img> data URI instead.
_LOGO = (
    '<img width="36" height="36" alt="" src="data:image/svg+xml;base64,'
    + base64.b64encode(_LOGO_SVG.encode("utf-8")).decode("ascii") + '">'
)

# Colours are pinned here (not only in .streamlit/config.toml) so the page looks
# the same even if Streamlit starts with its default dark theme.
_CSS = """
<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"], #MainMenu, footer {
  display: none !important;
}
html, body, .stApp { background:#F6F7F9 !important; color:#101828; color-scheme:light; }
.block-container { max-width: 1080px; padding-top: 2rem; padding-bottom: 4rem; }

/* File uploader */
[data-testid="stFileUploaderDropzone"] { background:#FFFFFF !important; border:1px dashed #D0D5DD !important;
  border-radius:.5rem; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:#1E3A5F !important; }
[data-testid="stFileUploaderDropzone"] svg { color:#98A2B3 !important; fill:#98A2B3 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] span { color:#344054 !important; font-size:.92rem; }
[data-testid="stFileUploaderDropzoneInstructions"] small { display:none !important; }
[data-testid="stFileUploaderDropzone"] button { background:#1E3A5F !important; color:#FFFFFF !important;
  border:1px solid #1E3A5F !important; }
[data-testid="stFileUploaderDropzone"] button:hover { background:#16304F !important; }
[data-testid="stFileUploaderFile"] { background:#FFFFFF; border:1px solid #E4E7EC; border-radius:.5rem;
  padding:.4rem .75rem; margin-top:.5rem; }
[data-testid="stFileUploaderFile"] * { color:#344054 !important; }
[data-testid="stFileUploaderDeleteBtn"] button { background:transparent !important; }

/* Buttons */
[data-testid="stDownloadButton"] button { background:#FFFFFF !important; color:#344054 !important;
  border:1px solid #D0D5DD !important; }
[data-testid="stDownloadButton"] button:hover { border-color:#1E3A5F !important; color:#1E3A5F !important; }
button[data-testid="stBaseButton-segmented_control"] { background:#FFFFFF !important; color:#344054 !important;
  border-color:#D0D5DD !important; }
button[data-testid="stBaseButton-segmented_controlActive"] { background:#1E3A5F !important;
  color:#FFFFFF !important; border-color:#1E3A5F !important; }
[data-testid="stDownloadButton"] button *, button[data-testid^="stBaseButton-segmented"] * { color:inherit !important; }

/* Progress */
[data-testid="stProgress"] p { color:#475467 !important; font-size:.85rem; }
[data-testid="stProgress"] [role="progressbar"] > div > div { background:#E4E7EC !important; }
[data-testid="stProgress"] [role="progressbar"] > div > div > div { background:#1E3A5F !important; }

.cg-error { background:#FEF3F2; border:1px solid #FECDCA; border-radius:.5rem; padding:.8rem 1rem;
  color:#912018; font-size:.9rem; }
.cg-error b { color:#7A271A; }
.cg-topbar { display:flex; align-items:center; justify-content:space-between; gap:1rem;
  padding-bottom:1.25rem; border-bottom:1px solid #E4E7EC; margin-bottom:.5rem; }
.cg-brand { display:flex; align-items:center; gap:.75rem; }
.cg-name { font-size:1.25rem; font-weight:700; color:#101828; letter-spacing:-.01em; line-height:1.2; }
.cg-sub { font-size:.85rem; color:#667085; }
.cg-h2 { font-size:1.05rem; font-weight:600; color:#101828; margin:1rem 0 .2rem 0; }
.cg-muted { color:#667085; font-size:.875rem; }
.cg-steps { display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; }
.cg-step { background:#FFFFFF; border:1px solid #E4E7EC; border-radius:.5rem; padding:1rem 1.1rem; }
.cg-step-n { font-size:.72rem; font-weight:600; color:#1E3A5F; text-transform:uppercase; letter-spacing:.06em; }
.cg-step-t { font-weight:600; color:#101828; margin:.35rem 0 .2rem; }
.cg-doc { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; flex-wrap:wrap; margin-top:.5rem; }
.cg-doc-name { font-size:1.1rem; font-weight:600; color:#101828; word-break:break-all; }
.cg-kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; }
.cg-kpi { background:#FFFFFF; border:1px solid #E4E7EC; border-top:3px solid var(--c);
  border-radius:.5rem; padding:.9rem 1.1rem; }
.cg-kpi-v { font-size:1.75rem; font-weight:700; color:#101828; line-height:1.1; }
.cg-kpi-l { font-size:.8rem; color:#667085; margin-top:.25rem; }
.cg-note { font-size:.85rem; color:#475467; background:#FFFFFF; border:1px solid #E4E7EC;
  border-left:3px solid #98A2B3; border-radius:.5rem; padding:.6rem .9rem; }
.cg-note.warn { border-left-color:#F79009; }
.cg-list { display:flex; flex-direction:column; gap:.75rem; }
.cg-card { background:#FFFFFF; border:1px solid #E4E7EC; border-left:4px solid var(--c);
  border-radius:.5rem; padding:1rem 1.15rem; }
.cg-card-head { display:flex; align-items:center; gap:.65rem; flex-wrap:wrap; }
.cg-badge { font-size:.7rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em;
  color:var(--fg); background:var(--bg); border-radius:999px; padding:.15rem .55rem; }
.cg-type { font-weight:600; color:#101828; font-size:1rem; }
.cg-meta { color:#667085; font-size:.82rem; margin-left:auto; }
.cg-why { color:#344054; font-size:.9rem; margin-top:.45rem; }
.cg-card details { margin-top:.6rem; }
.cg-card summary { cursor:pointer; color:#1E3A5F; font-size:.85rem; font-weight:500; list-style:none; }
.cg-card summary::-webkit-details-marker { display:none; }
.cg-card summary::before { content:"\\25B8"; display:inline-block; margin-right:.4rem; transition:transform .15s; }
.cg-card details[open] summary::before { transform:rotate(90deg); }
.cg-sec { font-size:.7rem; font-weight:600; color:#667085; text-transform:uppercase;
  letter-spacing:.06em; margin:.9rem 0 .35rem; }
.cg-quote { background:#F9FAFB; border:1px solid #EAECF0; border-radius:.4rem; padding:.75rem .9rem;
  color:#344054; font-size:.88rem; line-height:1.55; max-height:260px; overflow:auto; }
.cg-text { color:#344054; font-size:.9rem; line-height:1.55; }
.cg-rewrite { background:#F5F8FF; border:1px solid #D1E0FF; border-radius:.4rem; padding:.75rem .9rem;
  color:#1E3A5F; font-size:.88rem; line-height:1.55; }
.cg-empty { text-align:center; color:#667085; font-size:.9rem; padding:2rem 0; }
.cg-footer { margin-top:2rem; padding-top:1rem; border-top:1px solid #E4E7EC; color:#98A2B3; font-size:.78rem; }
@media (max-width: 800px) {
  .cg-kpis { grid-template-columns:repeat(2,1fr); }
  .cg-steps { grid-template-columns:1fr; }
  .cg-meta { margin-left:0; }
}
</style>
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _esc(text: Any) -> str:
    """HTML-escape text and keep line breaks."""
    return html.escape(str(text)).replace("\n", "<br>")


@st.cache_resource(show_spinner=False)
def get_pipeline() -> ContractGuardPipeline:
    """Load the classifier, playbook and LLM client once per server process."""
    return ContractGuardPipeline(CONFIG_PATH)


def why_flagged(finding: Finding, playbook: dict[str, Any]) -> str:
    """Human-readable reason: the rule that fired, else the playbook description."""
    if finding.rule_id:
        return finding.rule_message
    entry = playbook.get("labels", {}).get(finding.type)
    if entry and entry.get("description"):
        return str(entry["description"])
    return "Detected clause type. Not covered by the risk playbook, so treated as low risk."


def _meta_line(finding: Finding) -> str:
    parts: list[str] = []
    heading = (finding.section_heading or "").strip().rstrip(":.;").strip()
    if heading:
        parts.append(f"Section {heading}" if heading[0].isdigit() else heading.title())
    parts.append(f"Page {finding.page}")
    parts.append(f"Confidence {round(finding.probability * 100)}%")
    return " · ".join(parts)


def result_to_csv(result: AnalysisResult, playbook: dict[str, Any]) -> str:
    """Flatten findings into a reviewer-friendly CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["risk_level", "clause_type", "confidence", "section", "page",
                     "why_flagged", "clause_text", "assessment", "suggested_revision"])
    for f in result.findings:
        exp = f.explanation or {}
        ok = exp.get("status") == "ok"
        writer.writerow([f.risk_level, f.type, round(f.probability, 3), f.section_heading or "",
                         f.page, why_flagged(f, playbook), f.quoted_text,
                         exp.get("explanation", "") if ok else "",
                         exp.get("safer_rewrite", "") if ok else ""])
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def render_topbar() -> None:
    st.html(
        '<div class="cg-topbar"><div class="cg-brand">' + _LOGO
        + '<div><div class="cg-name">ContractGuard</div>'
        + '<div class="cg-sub">Contract risk review</div></div></div></div>'
    )


def render_landing() -> None:
    steps = [
        ("Step 1", "Upload", "Add a contract PDF with selectable text. Scanned pages are flagged."),
        ("Step 2", "Analyze", "Each clause is identified and checked for commercial risk."),
        ("Step 3", "Review", "Clauses are ranked by risk, with the source text and page."),
    ]
    cards = "".join(
        f'<div class="cg-step"><div class="cg-step-n">{n}</div><div class="cg-step-t">{t}</div>'
        f'<div class="cg-muted">{d}</div></div>'
        for n, t, d in steps
    )
    st.html(f'<div class="cg-steps">{cards}</div>')


def render_summary(result: AnalysisResult, pipeline: ContractGuardPipeline) -> None:
    counts = result.level_counts
    st.html(
        f'<div class="cg-doc"><div class="cg-doc-name">{_esc(result.source)}</div>'
        f'<div class="cg-muted">{result.num_pages} pages · {result.num_clauses} clauses analyzed · '
        f'{len(result.findings)} findings</div></div>'
    )
    kpis = [
        ("High risk", counts["high"], LEVELS["high"]["line"]),
        ("Medium risk", counts["medium"], LEVELS["medium"]["line"]),
        ("Low risk", counts["low"], LEVELS["low"]["line"]),
        ("Clauses analyzed", result.num_clauses, "#1E3A5F"),
    ]
    st.html(
        '<div class="cg-kpis">' + "".join(
            f'<div class="cg-kpi" style="--c:{color}"><div class="cg-kpi-v">{value}</div>'
            f'<div class="cg-kpi-l">{label}</div></div>'
            for label, value, color in kpis
        ) + "</div>"
    )
    notes: list[str] = []
    if result.scanned_pages:
        pages = ", ".join(str(p) for p in result.scanned_pages)
        notes.append(f'<div class="cg-note warn">Pages {pages} contain little or no selectable text '
                     "and may be scanned images. Their content was not analyzed.</div>")
    if pipeline.llm_client is None:
        notes.append('<div class="cg-note">Written assessments are currently unavailable. '
                     "Risk detection and scoring are unaffected.</div>")
    if notes:
        st.html("".join(notes))


def render_finding(f: Finding, pipeline: ContractGuardPipeline) -> str:
    """Return the HTML card for one finding."""
    level = LEVELS[f.risk_level]
    body = [f'<div class="cg-sec">Clause text</div><div class="cg-quote">{_esc(f.quoted_text)}</div>']
    exp = f.explanation or {}
    if exp.get("status") == "ok":
        body.append(f'<div class="cg-sec">Assessment</div><div class="cg-text">{_esc(exp.get("explanation", ""))}</div>')
        if exp.get("safer_rewrite"):
            body.append(f'<div class="cg-sec">Suggested revision</div>'
                        f'<div class="cg-rewrite">{_esc(exp["safer_rewrite"])}</div>')
    elif f.explanation is not None:
        body.append('<div class="cg-sec">Assessment</div><div class="cg-muted">'
                    "Not available for this clause.</div>")
    return (
        f'<div class="cg-card" style="--c:{level["line"]};--fg:{level["fg"]};--bg:{level["bg"]}">'
        f'<div class="cg-card-head"><span class="cg-badge">{level["label"]}</span>'
        f'<span class="cg-type">{_esc(f.type)}</span><span class="cg-meta">{_esc(_meta_line(f))}</span></div>'
        f'<div class="cg-why">{_esc(why_flagged(f, pipeline.playbook))}</div>'
        f'<details><summary>Clause text and recommendation</summary>{"".join(body)}</details></div>'
    )


def render_findings(result: AnalysisResult, pipeline: ContractGuardPipeline) -> None:
    st.html('<div class="cg-h2">Findings</div><div class="cg-muted">Most significant risks first.</div>')
    counts = {"All": len(result.findings), **{LEVELS[k]["label"]: v for k, v in result.level_counts.items()}}
    left, mid, right = st.columns([3, 1, 1], vertical_alignment="bottom")
    with left:
        choice = st.segmented_control(
            "Filter", FILTERS, default="All", key="cg_filter",
            format_func=lambda o: f"{o} ({counts.get(o, 0)})", label_visibility="collapsed",
        ) or "All"
    with mid:
        st.download_button("Export JSON", json.dumps(result.to_dict(), indent=2),
                           file_name=f"{Path(result.source).stem}_contractguard.json",
                           mime="application/json", use_container_width=True)
    with right:
        st.download_button("Export CSV", result_to_csv(result, pipeline.playbook),
                           file_name=f"{Path(result.source).stem}_contractguard.csv",
                           mime="text/csv", use_container_width=True)

    shown = [f for f in result.findings if choice == "All" or f.risk_level == choice.lower()]
    if not shown:
        st.html('<div class="cg-empty">No findings at this risk level.</div>')
        return
    st.html('<div class="cg-list">' + "".join(render_finding(f, pipeline) for f in shown) + "</div>")


def render_results(result: AnalysisResult, pipeline: ContractGuardPipeline) -> None:
    render_summary(result, pipeline)
    if result.findings:
        render_findings(result, pipeline)
    else:
        st.html('<div class="cg-empty">No reviewable clauses were found in this document.</div>')


def render_footer() -> None:
    st.html('<div class="cg-footer">ContractGuard is a decision-support tool and does not provide legal advice. '
            "It covers common commercial clause types; unusual clauses may not be flagged."
            "</div>")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def analyze_upload(pipeline: ContractGuardPipeline, name: str, data: bytes) -> AnalysisResult:
    """Run the pipeline on uploaded bytes with a staged progress bar."""
    bar = st.progress(0.0, text="Preparing")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
        handle.write(data)
        tmp_path = Path(handle.name)
    try:
        if "progress" in inspect.signature(pipeline.analyze).parameters:
            result = pipeline.analyze(
                tmp_path, progress=lambda msg, frac: bar.progress(min(max(frac, 0.0), 1.0), text=msg)
            )
        else:  # pipeline object cached before the progress hook existed
            bar.progress(0.3, text="Analyzing contract")
            result = pipeline.analyze(tmp_path)
        result.source = name
        return result
    finally:
        tmp_path.unlink(missing_ok=True)
        bar.empty()


def main() -> None:
    st.set_page_config(page_title="ContractGuard", page_icon=":material/verified_user:", layout="wide")
    inject_css()

    holder = st.empty()
    holder.html('<div class="cg-muted">Loading…</div>')
    pipeline = get_pipeline()
    holder.empty()

    max_mb = int(st.get_option("server.maxUploadSize"))
    render_topbar()
    st.html('<div class="cg-h2">Analyze a contract</div>'
            f'<div class="cg-muted">PDF with selectable text, up to {max_mb} MB.</div>')
    uploaded = st.file_uploader("Contract PDF", type="pdf", label_visibility="collapsed")

    if uploaded is None:
        render_landing()
        render_footer()
        return

    data = uploaded.getvalue()
    key = hashlib.sha256(data).hexdigest()
    if st.session_state.get("cg_key") != key:
        try:
            st.session_state["cg_result"] = analyze_upload(pipeline, uploaded.name, data)
            st.session_state["cg_key"] = key
        except Exception as exc:  # noqa: BLE001 - show a clean error instead of a traceback
            st.session_state.pop("cg_key", None)
            st.html('<div class="cg-error"><b>This PDF could not be analyzed.</b> '
                    f"{_esc(exc)}</div>")
            render_footer()
            return

    render_results(st.session_state["cg_result"], pipeline)
    render_footer()


if __name__ == "__main__":
    main()
