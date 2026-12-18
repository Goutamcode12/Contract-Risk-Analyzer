# ContractGuard

ContractGuard reads a contract PDF and tells you which clauses carry risk. For
each one you get the clause type, its risk level (high, medium or low), the exact
text from the contract, the page it is on and the reason it was flagged. For the
riskiest clauses it also writes a short plain-English explanation and suggests a
safer wording.

![Model comparison](reports/model_comparison.png)

## What it does, in simple terms

Think of it as a careful first reader for contracts:

1. **It reads the PDF** and pulls out the text, page by page.
2. **It splits the text into clauses**, using section headings and numbering.
3. **It recognises what each clause is.** A language model trained on real
   commercial contracts labels each clause as one of 41 clause types, such as
   *Non-Compete*, *Cap On Liability*, *Renewal Term* or *Exclusivity*.
4. **It scores the risk** using a rulebook (the "playbook") that says how serious
   each clause type is, plus extra checks such as "non-compete longer than 12
   months" or "renewal notice longer than 30 days".
5. **It explains the risky clauses.** A local AI model writes a two-sentence
   explanation and one safer rewrite for each high and medium finding.
6. **It shows a ranked report** in a web app, with export to JSON or CSV.

## How it is built

```mermaid
flowchart LR
    A[Contract PDF] --> B[Read<br/>text, pages, positions]
    B --> C[Split<br/>headings and numbering<br/>into clauses]
    C --> D[Classify<br/>fine-tuned Legal-BERT<br/>41 clause types]
    D --> E[Score risk<br/>confidence x playbook severity<br/>high / medium / low]
    E --> F[Explain<br/>local LLM via Ollama<br/>quote-checked]
    E --> G[Ranked report<br/>web app, API, JSON, CSV]
    F --> G
```

### The building blocks

| Layer | What it is | Where |
|---|---|---|
| PDF reading | PyMuPDF extracts text blocks with page numbers and character positions | `src/ingest.py` |
| Clause splitting | Rule-based splitter driven by heading patterns in the config | `src/segment.py` |
| Clause classifier | Legal-BERT fine-tuned on CUAD. Long clauses are read in overlapping windows, and each clause type has its own tuned threshold | `src/predict.py` |
| Risk engine | YAML playbook: a severity per clause type plus rule checks (durations, notice periods, key phrases) | `src/risk.py`, `config/playbook.yaml` |
| Explanations | Local LLM (`llama3.2:3b` through Ollama) returning structured JSON. Any quote it gives must appear word for word in the clause | `src/explain.py` |
| Orchestration | Runs every step in order and reports progress | `src/pipeline.py` |
| REST API | FastAPI: `GET /health`, `POST /analyze` (upload a PDF) | `api/main.py` |
| Web app | Streamlit app with upload, risk summary, filters and export | `ui/app.py` |
| Packaging | Docker image for the API | `Dockerfile` |

### Design choices

- **Each tool does one job.** The trained model decides *what* a clause is, the
  playbook decides *how risky* it is, and the LLM only *explains*. The LLM never
  classifies or scores, so the risk results are repeatable.
- **The risk rules are visible.** Severity and checks live in a readable YAML
  file, and every finding shows the rule that set its level.
- **Explanations are quote-checked.** If the LLM returns a quote that is not in
  the contract, its answer is discarded.
- **It runs on your own machine.** The classifier and the LLM both run locally,
  so contracts are not sent to an outside service. An Anthropic API client is
  also included as an optional alternative.
- **There are no magic numbers in the code.** Paths, model settings, thresholds,
  risk weights and heading patterns all live in `config.yaml`.

### Risk scoring

```
risk score = model confidence x severity weight
severity weights: 1 -> 0.20, 2 -> 0.55, 3 -> 1.00
high >= 0.50, medium >= 0.35, otherwise low
```

Examples from the playbook:

- *Uncapped Liability*, *Liquidated Damages*: severity 3, so **high**
- *Non-Compete* longer than 12 months: raised to **high**
- *Notice Period To Terminate Renewal* over 30 days: raised to **high**
- *Governing Law*: severity 1, so it stays **low** even at full confidence

## Training data

- **[CUAD](https://huggingface.co/datasets/theatticusproject/cuad-qa)**: 510 real
  commercial contracts annotated by legal experts across 41 clause types.
- The question-answer format was converted into labelled clauses, with "None"
  examples drawn from the same contracts.
- The split is **by contract**: 357 train, 76 validation and 77 test contracts.
  No contract appears in more than one split, and a unit test checks this.
- Final size: **14,457 train / 3,131 validation / 3,000 test** examples across
  42 labels (41 clause types + `None`).

## Results

All models were scored on the same held-out test set: 3,000 examples from 77
contracts the models never saw. Thresholds were tuned on validation data only.

| Model | Micro-F1 | Macro-F1 | Size (MB) | CPU time per clause |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.809 | 0.648 | 17 | 4.4 ms |
| **Legal-BERT (used in the app)** | **0.885** | **0.725** | 419 | 54 ms |
| DeBERTa-v3-base | 0.866 | 0.675 | 714 | 123 ms |

Legal-BERT has the best scores. It is also smaller than DeBERTa and about twice as
fast on CPU, so it is the model the app uses. More charts and breakdowns are in
`reports/`: per-label F1, rare-label F1, top confusions and an error analysis of
30 examples.

## Running it

**Requirements:** Python 3.11, plus [Ollama](https://ollama.com) for the written
explanations.

```bash
# 1. Install
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Get the local LLM for explanations
ollama pull llama3.2:3b

# 3. Put the trained model in checkpoints/legal_bert/
#    (model.safetensors, tokenizer files and thresholds.json)

# 4. Start the web app
streamlit run ui/app.py           # opens http://localhost:8501
```

Other ways to run it:

```bash
# Command line
python -m src.pipeline path/to/contract.pdf

# REST API
uvicorn api.main:app --reload     # GET /health, POST /analyze

# Docker (API)
docker build -t contractguard .
docker run -p 8000:8000 -v "$PWD/checkpoints:/app/checkpoints" contractguard

# Tests
python -m pytest tests/ -q
```

### Rebuilding the model from scratch

```bash
python -m src.data_prep           # build the clause dataset from CUAD
python -m src.baseline            # TF-IDF baseline
# Fine-tune on a Colab T4 GPU: notebooks/train_transformers_colab.ipynb
python -m src.evaluate            # metrics, charts and error analysis into reports/
```

Seeds are fixed (`seed: 42`), and every number in this README comes from files
in `reports/`.

## Project layout

```
contractguard/
  config.yaml                 all settings
  config/playbook.yaml        risk rules
  src/
    data_prep.py  baseline.py  train.py  evaluate.py    training side
    ingest.py  segment.py  predict.py  risk.py          analysis side
    explain.py  pipeline.py  ood.py                     explanations, orchestration, clause-level evaluation
  api/main.py                 REST API
  ui/app.py                   web app
  .streamlit/config.toml      web app theme
  notebooks/                  Colab training notebook
  scripts/                    PDF helpers
  tests/                      pytest suite
  reports/                    metrics and charts
  Dockerfile
```
