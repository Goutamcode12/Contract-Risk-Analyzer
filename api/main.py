"""Stage 8: FastAPI service for ContractGuard.

Endpoints:
    GET  /health   - liveness + which model is loaded.
    POST /analyze  - upload a contract PDF, get ranked risky clauses as JSON.

The heavy pipeline (model + playbook) is loaded once at startup and reused.
LLM explanations are enabled only when an API key is configured; otherwise the
service still returns risk results with explanations marked unavailable.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.pipeline import ContractGuardPipeline

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the pipeline once when the server starts."""
    model_key = os.environ.get("CONTRACTGUARD_MODEL")  # optional override
    app.state.pipeline = ContractGuardPipeline(CONFIG_PATH, model_key=model_key)
    app.state.model_key = model_key or app.state.pipeline.cfg["training"]["active_model"]
    yield
    app.state.pipeline = None


app = FastAPI(
    title="ContractGuard",
    description="Clause-level contract risk analysis.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness probe and loaded-model report."""
    pipeline: ContractGuardPipeline | None = getattr(app.state, "pipeline", None)
    return {
        "status": "ok" if pipeline is not None else "loading",
        "model": getattr(app.state, "model_key", None),
        "explanations_enabled": bool(pipeline and pipeline.llm_client is not None),
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> dict[str, Any]:
    """Analyze an uploaded contract PDF and return ranked risky clauses."""
    pipeline: ContractGuardPipeline | None = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model still loading.")

    filename = file.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
            handle.write(data)
            tmp_path = Path(handle.name)
        result = pipeline.analyze(tmp_path)
        result.source = filename  # report the uploaded name, not the temp file
    except Exception as exc:  # noqa: BLE001 - surface a clean 422 to the client
        raise HTTPException(status_code=422, detail=f"Failed to analyze PDF: {exc}")
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    return result.to_dict()
