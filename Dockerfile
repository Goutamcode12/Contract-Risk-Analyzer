# ContractGuard API image (Stage 8).
#
# The fine-tuned model lives in checkpoints/ (gitignored, ~0.5 GB for
# Legal-BERT). Either bake it into the image by having it present at build time,
# or mount it at runtime:
#   docker build -t contractguard .
#   docker run -p 8000:8000 -v "$PWD/checkpoints:/app/checkpoints" contractguard
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code and config.
COPY config.yaml .
COPY config/ ./config/
COPY src/ ./src/
COPY api/ ./api/

# Model checkpoints (present at build time, or mount with -v at runtime).
COPY checkpoints/ ./checkpoints/
COPY data/processed/cuad_label_map.json ./data/processed/cuad_label_map.json

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
