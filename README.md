# MLOps Batch Signal Pipeline

A production-style batch ML pipeline that demonstrates **reproducibility**, **observability**, and **deployment readiness** through a minimal trading-signal computation job.

---

## Project Structure

```
mlops-batch-pipeline/
├── run.py              # Main pipeline entry point
├── config.yaml         # Job configuration (seed, window, version)
├── data.csv            # Sample OHLCV input data (10,000 rows)
├── generate_data.py    # Helper to regenerate data.csv deterministically
├── requirements.txt    # Pinned Python dependencies
├── Dockerfile          # Container definition (python:3.9-slim)
├── .dockerignore       # Build context exclusions
├── metrics.json        # Sample success output
├── run.log             # Sample structured log output
└── README.md           # This file
```

---

## Local Setup

**Prerequisites:** Python 3.9+, pip

```bash
# 1. Clone / navigate to project root
cd mlops-batch-pipeline

# 2. Create an isolated virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install pinned dependencies
pip install -r requirements.txt
```

---

## Local Execution

```bash
python run.py \
  --input    data.csv     \
  --config   config.yaml  \
  --output   metrics.json \
  --log-file run.log
```

Expected outputs:
- **stdout** — formatted JSON metrics
- **metrics.json** — machine-readable metrics file
- **run.log** — structured pipeline log

To regenerate `data.csv` from scratch (deterministic):
```bash
python generate_data.py
```

---

## Docker Build & Run

```bash
# Build the image
docker build -t mlops-task .

# Run the container (evaluator command)
docker run --rm mlops-task

# Optional: retrieve output files on host
docker run --rm -v $(pwd)/output:/app mlops-task
# → output/metrics.json and output/run.log will appear locally
```

Exit codes:
- `0` — pipeline completed successfully
- `1` — pipeline failed (error details in metrics.json and stdout)

---

## Architecture

```
CLI args (argparse)
        │
        ▼
┌───────────────────┐
│  configure_logging│  ← dual-sink: file + stdout
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│   load_config()   │  ← YAML parse → validate required keys
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│    load_data()    │  ← CSV parse → 4 validation checks
└────────┬──────────┘
         │
         ▼
┌──────────────────────┐
│ compute_rolling_mean │  ← pandas .rolling(window).mean()
└────────┬─────────────┘
         │  drop NaN warm-up rows
         ▼
┌───────────────────┐
│ generate_signals()│  ← signal = 1 if close > rolling_mean
└────────┬──────────┘
         │
         ▼
┌──────────────────────┐
│  build_*_metrics()   │  ← success or error payload
└────────┬─────────────┘
         │
         ▼
┌───────────────────┐
│  write_metrics()  │  ← metrics.json (always written)
└───────────────────┘
```

Each step is an isolated, single-responsibility function. The orchestrator (`run_pipeline`) wires them together and the `main` function handles all exception routing and exit codes.

---

## Reproducibility

Three mechanisms guarantee bit-for-bit identical outputs on repeated runs:

| Mechanism | Implementation |
|-----------|---------------|
| **RNG seed** | `numpy.random.seed(config["seed"])` — set before any computation |
| **Pinned dependencies** | `requirements.txt` locks major/minor versions |
| **Deterministic data** | `generate_data.py` uses the same seed to produce `data.csv` |

With the same `config.yaml` and `data.csv`, every run produces an identical `metrics.json`. This is a hard requirement for auditability in production ML systems.

---

## Observability

The pipeline emits logs at **every meaningful state transition**:

| Log event | Level |
|-----------|-------|
| Job start with all CLI args | INFO |
| Config loaded (full dict) | INFO |
| Config validated | INFO |
| RNG seed applied | INFO |
| Rows loaded + column names | INFO |
| Rolling mean computed + NaN count | INFO |
| Signals generated + signal_rate | INFO |
| Metrics summary | INFO |
| Job completion status | INFO |
| Any validation failure | ERROR |
| Any unexpected exception | CRITICAL |

Logs are written simultaneously to:
- **File** (`run.log`) — for post-mortem analysis and archiving
- **Stdout** — for Docker/container log aggregation (CloudWatch, Datadog, etc.)

The `metrics.json` file acts as a machine-readable health signal that any downstream monitoring system can scrape.

---

## Error Handling

The pipeline follows a **fail-safe** contract:

> **`metrics.json` is ALWAYS written, even on failure.**

This ensures downstream consumers (schedulers, alerting systems) can always query the job's outcome programmatically without parsing log files.

| Error type | Behaviour |
|------------|-----------|
| Missing input file | `FileNotFoundError` → error metrics + exit 1 |
| Malformed CSV | `ValueError` → error metrics + exit 1 |
| Empty CSV | `ValueError` → error metrics + exit 1 |
| Missing `close` column | `ValueError` → error metrics + exit 1 |
| Invalid/missing YAML | `ValueError` or `KeyError` → error metrics + exit 1 |
| Missing config keys | `KeyError` → error metrics + exit 1 |
| Any unexpected error | Broad `except` → error metrics + exit 1 |

The broad catch-all at the bottom of `main()` is intentional production practice: it guarantees the metrics contract even for unanticipated runtime failures.

---

## Example Output

**Success — stdout + metrics.json:**

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.5038,
  "latency_ms": 45,
  "seed": 42,
  "status": "success"
}
```

**Failure (missing file) — stdout + metrics.json:**

```json
{
  "version": "unknown",
  "status": "error",
  "error_message": "Input file not found: missing.csv"
}
```

**Sample run.log:**

```
2026-05-09T08:39:00 | INFO     | __main__ | ============================================================
2026-05-09T08:39:00 | INFO     | __main__ | Job started  |  pipeline=signal-batch  |  version=run.py
2026-05-09T08:39:00 | INFO     | __main__ | Config loaded: {'seed': 42, 'window': 5, 'version': 'v1'}
2026-05-09T08:39:00 | INFO     | __main__ | Config validated. Keys present: ['seed', 'window', 'version']
2026-05-09T08:39:00 | INFO     | __main__ | RNG seed set: seed=42
2026-05-09T08:39:00 | INFO     | __main__ | Rows loaded: 10000  |  Columns: [...]
2026-05-09T08:39:00 | INFO     | __main__ | NaN warm-up rows dropped: 4  |  Rows remaining: 9996
2026-05-09T08:39:00 | INFO     | __main__ | Signals generated  |  rows=9996  |  signal_rate=0.5038
2026-05-09T08:39:00 | INFO     | __main__ | Job completed successfully. status=success
```

---

## Deterministic Execution Guarantee

Running the pipeline twice in a row with the same inputs produces **identical** outputs:

```bash
python run.py --input data.csv --config config.yaml --output metrics1.json --log-file run1.log
python run.py --input data.csv --config config.yaml --output metrics2.json --log-file run2.log
diff metrics1.json metrics2.json  # → no diff (except latency_ms which is wall-clock)
```

`latency_ms` reflects real elapsed time and will naturally vary; all computed values (`value`, `rows_processed`, `signal_rate`) are fully deterministic.

---

## Future Production Scaling

The following upgrades would be appropriate for a production system (not implemented — each would require scope review):

| Upgrade | Why |
|---------|-----|
| **Pydantic config validation** | Richer type checking and error messages |
| **Pytest + hypothesis** | Property-based unit tests for signal logic |
| **Structured JSON logging** | Machine-parseable logs for log aggregation platforms |
| **GitHub Actions CI** | Lint + test on every PR |
| **Multi-stage Docker build** | Smaller final image (builder vs runner layers) |
| **MLflow experiment tracking** | Run comparison and model registry |
| **Parquet input support** | Faster I/O for large datasets |
| **Airflow / Prefect DAG** | Scheduled orchestration with retry logic |
| **Prometheus metrics endpoint** | Real-time pipeline health dashboard |