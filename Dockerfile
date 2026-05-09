# ── Dockerfile ─────────────────────────────────────────────────────────────
# Base: python:3.9-slim (Debian Bullseye, minimal attack surface)
# Strategy: single-stage build — keeps the image small and avoids
#            multi-stage complexity that hasn't been approved.
# ────────────────────────────────────────────────────────────────────────────

FROM python:3.9-slim

# --- Labels (OCI image spec) -----------------------------------------------
LABEL maintainer="mlops-engineer"
LABEL description="Batch ML signal pipeline — MLOps internship assessment"
LABEL version="v1"

# --- System hardening -------------------------------------------------------
# Disable .pyc bytecode files and stdout/stderr buffering for clean container
# logs; both are best-practice for containerised Python workloads.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# --- Working directory -------------------------------------------------------
WORKDIR /app

# --- Dependencies (cached layer) -------------------------------------------
# Copy requirements first so Docker can cache this layer independently of
# application code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# --- Application code -------------------------------------------------------
COPY run.py       .
COPY config.yaml  .
COPY data.csv     .

# --- Runtime command --------------------------------------------------------
# Outputs (metrics.json, run.log) are written inside the container at /app.
# Mount a volume at /app/output if you need to retrieve them on the host:
#   docker run --rm -v $(pwd)/output:/app mlops-task
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]