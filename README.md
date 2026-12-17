# ContractGuard

Upload a contract PDF and get back a **ranked list of risky clauses** — each with
its clause type, a risk level, the exact quoted text, the page number, and the
rule that fired. Clause types are predicted by a **fine-tuned Legal-BERT model**,
risk is scored by a transparent **playbook**, and an LLM is used only to explain
flagged clauses in plain English (never to classify or to invent facts).

## Problem

Reviewing contracts by hand is slow and inconsistent. The risky parts
(uncapped liability, long non-competes, auto-renewals, exclusivity, IP
assignment) are scattered across dozens of pages. ContractGuard turns a raw PDF
into a triaged report so a reviewer can jump straight to what matters — and see
*why* each clause was flagged.

## Architecture

```mermaid
flowchart LR
    A[Contract PDF] --> B[Ingest<br/>PyMuPDF: text blocks,<br/>pages, char offsets]
    B --> C[Segment<br/>headings + sentence split<br/>→ clauses]
    C --> D[Classify<br/>fine-tuned Legal-BERT<br/>multi-label + thresholds]
    D --> E[Risk score<br/>probability × playbook severity<br/>→ high / medium / low]
    E --> F[Explain<br/>LLM: plain-English + rewrite<br/>quote-guardrailed]
    E --> G[Ranked risk report<br/>type, level, page, quote, rule]
    F --> G
```

| Stage | Module | What it does |
|---|---|---|
| 1 | `src/data_prep.py` | CUAD-QA → multi-label clause dataset, split **by contract** |
| 2 | `src/baseline.py` | TF-IDF + one-vs-rest logistic regression baseline |
| 3 | `src/train.py` + `notebooks/` | Fine-tune Legal-BERT / DeBERTa (Colab T4) |
| 4 | `src/evaluate.py` | Metrics, latency, size, confusion + error analysis |
| 5 | `src/ingest.py`, `src/segment.py` | PDF → clauses (page + offsets) |
| 6 | `src/risk.py`, `config/playbook.yaml` | Playbook risk scoring |
| 7 | `src/explain.py` | LLM explanations with a quote guardrail |
| 8 | `api/main.py`, `ui/app.py`, `Dockerfile` | FastAPI + Streamlit UI |
| — | `src/pipeline.py` | Runs every stage end to end |

## Datasets

- **[CUAD](https://huggingface.co/datasets/theatticusproject/cuad-qa)** (`theatticusproject/cuad-qa`) — 510 commercial
  contracts with expert clause annotations. It ships as extractive QA, so
  `data_prep.py` converts each answer span into a labelled example, samples
  negative ("None") sentences from the same contracts, and splits **by contract**
  (357 train / 76 val / 77 test contracts) so no contract appears in two splits.
  A unit test proves zero contract overlap.
- **[LexGLUE `unfair_tos`](https://huggingface.co/datasets/coastalcph/lex_glue)** (`coastalcph/lex_glue`) — loaded and
  stat-reported for a future fairness model.

Processed dataset: **14,457 train / 3,131 val / 3,000 test** examples across
**42 labels** (41 clause types + `None`).

## Results

All three models are evaluated on the **same held-out test set** (3,000 examples
from 77 unseen contracts); per-label thresholds are tuned on validation only.

| Model | Micro-F1 | Macro-F1 | Size (MB) | CPU latency / clause |
|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.809 | 0.648 | 17 | 4.4 ms |
| **Legal-BERT** ⭐ | **0.885** | **0.725** | 419 | 54 ms |
| DeBERTa-v3-base | 0.866 | 0.675 | 714 | 123 ms |

**Legal-BERT wins on every axis that matters here** — best F1, smallest of the
two transformers, and ~2× faster than DeBERTa on CPU — so it is the default
inference model. Charts: `reports/model_comparison.png`,
`reports/per_label_f1.png`, `reports/rare_labels_f1.png`,
`reports/top_confusions.png`.

### Error analysis (DeBERTa)

- **The hardest boundary is `None` vs. a clause type.** 7 of the top-10 confused
  pairs are `None` predicted as something (e.g. `None`→`Minimum Commitment` ×12,
  `None`→`Cap On Liability` ×8) — i.e. over-triggering on neutral text rather
  than confusing two real clause types.
- **Semantically close types blur:** `Exclusivity`→`Non-Compete` (×7),
  `Volume Restriction`→`Minimum Commitment` (×6),
  `Non-Transferable License`→`Anti-Assignment` (×6).
- **Rare labels improve with transformers but stay weak.** `Price Restrictions`
  (22 train) goes 0.0 → 0.40 F1 vs. the baseline; `Third Party Beneficiary`
  (28 train) 0.40 → 0.50. `Unlimited/All-You-Can-Eat-License` is 0.0 for every
  model — it has **0 test examples**, so F1 is undefined there.
- 30 misclassified examples with text + true/predicted labels are saved to
  `reports/error_analysis_30.csv` for manual review.

## Risk scoring

`config/playbook.yaml` holds one entry per clause type with a base severity
(1–3) and optional checks. `risk_score = probability × severity_weight`, mapped
to **high / medium / low**, and the rule that set the severity is returned for
explainability. Examples:

- Non-compete **longer than 12 months** → high
- Auto-renewal **notice period over 30 days** → high
- **Uncapped liability** → high
- **Governing law** → low (stays low even at probability 1.0)

## Explanation layer (guardrailed)

For high/medium clauses only, the LLM is asked for a 2-sentence explanation and
one safer rewrite as JSON. **Guardrail:** any verbatim quote the model returns
must appear in the source clause (whitespace/case-insensitive); otherwise the
explanation is discarded and shown as "unavailable". The API key is read from
`ANTHROPIC_API_KEY`; if it is missing or a call fails, risk results are still
returned.

## How to run

```bash
# 1. Setup (Python 3.11)
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

# 2. Build the dataset (Stage 1) and baseline (Stage 2)
python -m src.data_prep
python -m src.baseline

# 3. Fine-tune (Stage 3) on Colab T4 using notebooks/train_transformers_colab.ipynb
#    Save checkpoints to Google Drive, then place them under checkpoints/legal_bert
#    and checkpoints/deberta (each with model.safetensors + thresholds.json).

# 4. Evaluate (Stage 4)
python -m src.evaluate

# 5. Make 3 held-out CUAD test PDFs (Stage 5 demo input)
python scripts/make_cuad_test_pdfs.py

# 6. Try the pieces
python -m src.segment data/raw/cuad_pdfs/jingwei_ip_agreement.pdf
python -m src.predict --text "The Employee shall not compete for 24 months."
python -m src.risk "Uncapped Liability" 0.8 "liability shall not be limited"

# 7. End to end (CLI)
python -m src.pipeline data/raw/cuad_pdfs/jingwei_ip_agreement.pdf --no-explain

# 8a. API
export ANTHROPIC_API_KEY=...        # optional, enables explanations
uvicorn api.main:app --reload       # GET /health, POST /analyze (multipart PDF)

# 8b. Web UI (the "upload & check" site)
streamlit run ui/app.py

# Tests
python -m pytest tests/ -q          # 69 passing
```

### Docker (API)

```bash
docker build -t contractguard .
docker run -p 8000:8000 -v "$PWD/checkpoints:/app/checkpoints" contractguard
```

## Reproducibility

Seeds are fixed everywhere (`seed: 42`). All paths, model names and
hyperparameters live in `config.yaml`; the risk playbook in `config/playbook.yaml`.
No metric in this README is hand-typed — every number comes from `reports/`,
produced by code that ran.

## Limitations

- **Same-distribution test.** Held-out CUAD contracts measure generalization
  correctly, but they are still CUAD; performance on very different contract
  styles is unmeasured.
- **Demo PDFs are rendered from CUAD text** (the original CUAD PDF archive is
  ~500 MB). They are genuine CUAD content but clean digital PDFs, so the
  "possibly scanned" path is exercised by a unit test, not the demo contracts.
- **No OCR.** Image-only pages are flagged, not read.
- **Rare clause types are weak** (few training examples); treat low-support
  predictions with caution.
- **Segmentation** keys off headings; heavily flattened contracts fall back to
  sentence chunks and lose section headings.
- **Not legal advice.** ContractGuard triages; a lawyer decides.

## Repository layout

```
contractguard/
  config.yaml              config/playbook.yaml
  src/   ingest segment data_prep baseline train evaluate risk explain predict pipeline
  api/main.py              ui/app.py              Dockerfile
  scripts/make_cuad_test_pdfs.py
  notebooks/               tests/                 reports/
```
