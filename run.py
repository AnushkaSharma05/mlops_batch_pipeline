"""
run.py — Entry point for the MLOps batch signal pipeline.

Orchestrates config loading, data validation, feature computation,
signal generation, metrics emission, and structured logging.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── Constants ────────────────────────────────────────────────────────────────

REQUIRED_CONFIG_KEYS: list[str] = ["seed", "window", "version"]
CLOSE_COLUMN: str = "close"

# ── Logging setup ─────────────────────────────────────────────────────────────


def configure_logging(log_file: str) -> logging.Logger:
    """
    Configure root logger to write to both a file and stdout.

    Args:
        log_file: Path to the log file on disk.

    Returns:
        Configured Logger instance for this module.
    """
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format = "%Y-%m-%dT%H:%M:%S"

    handlers: list[logging.Handler] = [
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]

    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt=date_format,
        handlers=handlers,
    )

    return logging.getLogger(__name__)


# ── Config ────────────────────────────────────────────────────────────────────


def load_config(config_path: str) -> dict:
    """
    Parse and return the YAML configuration file.

    Args:
        config_path: Filesystem path to config.yaml.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the YAML is malformed or not a mapping.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open("r", encoding="utf-8") as fh:
        try:
            config = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in config: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Config file must be a YAML mapping (key: value pairs).")

    return config


def validate_config(config: dict) -> None:
    """
    Assert that all required keys are present in the config.

    Args:
        config: Parsed configuration dictionary.

    Raises:
        KeyError: If one or more required keys are absent.
    """
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise KeyError(f"Config is missing required keys: {missing}")


# ── Data loading ──────────────────────────────────────────────────────────────


def load_data(input_path: str) -> pd.DataFrame:
    """
    Read and validate the OHLCV CSV file.

    Validation checks (in order):
      1. File exists on disk.
      2. File is parseable as CSV.
      3. CSV is not empty.
      4. CSV contains the ``close`` column.

    Args:
        input_path: Filesystem path to the input CSV.

    Returns:
        Raw DataFrame with at least a ``close`` column.

    Raises:
        FileNotFoundError: Input file does not exist.
        ValueError: CSV is empty, malformed, or missing ``close``.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty — no rows to process.")

    if CLOSE_COLUMN not in df.columns:
        raise ValueError(
            f"CSV is missing required column '{CLOSE_COLUMN}'. "
            f"Found columns: {list(df.columns)}"
        )

    return df


# ── Feature computation ───────────────────────────────────────────────────────


def compute_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """
    Compute a rolling mean over a numeric Series.

    NaN handling strategy
    ---------------------
    The first ``window - 1`` rows will be NaN because there are fewer
    data points than the window size.  These rows are **dropped** before
    signal generation so that signals are only emitted on rows where the
    rolling mean is fully defined.  This is the correct behaviour for a
    production trading-signal pipeline: you never generate a signal
    without a complete lookback window.

    Args:
        series: Numeric series (the ``close`` prices).
        window: Lookback window for the rolling mean.

    Returns:
        Rolling-mean series, same length as ``series`` (NaN-prefixed).
    """
    return series.rolling(window=window).mean()


def generate_signals(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """
    Produce binary buy signals.

    Signal definition:
        signal = 1  if close > rolling_mean
        signal = 0  otherwise

    Rows where rolling_mean is NaN are excluded upstream; this function
    expects both series to be fully aligned and NaN-free.

    Args:
        close: Close prices (NaN-dropped).
        rolling_mean: Rolling mean values (NaN-dropped).

    Returns:
        Integer Series of 0 / 1 signals.
    """
    return (close > rolling_mean).astype(int)


# ── Metrics ───────────────────────────────────────────────────────────────────


def build_success_metrics(
    version: str,
    rows_processed: int,
    signal_rate: float,
    latency_ms: int,
    seed: int,
) -> dict:
    """
    Construct the success metrics payload.

    Args:
        version: Pipeline version string from config.
        rows_processed: Number of rows after NaN-drop.
        signal_rate: Fraction of rows where signal == 1.
        latency_ms: Wall-clock processing time in milliseconds.
        seed: RNG seed used for reproducibility.

    Returns:
        Dict ready for JSON serialisation.
    """
    return {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": latency_ms,
        "seed": seed,
        "status": "success",
    }


def build_error_metrics(version: str, error_message: str) -> dict:
    """
    Construct the error metrics payload.

    Args:
        version: Pipeline version string (may be "unknown" on early failure).
        error_message: Human-readable description of the failure.

    Returns:
        Dict ready for JSON serialisation.
    """
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


def write_metrics(metrics: dict, output_path: str) -> None:
    """
    Serialise metrics dict to a JSON file.

    Args:
        metrics: Dictionary of pipeline metrics.
        output_path: Destination file path.
    """
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)


# ── Pipeline orchestration ────────────────────────────────────────────────────


def run_pipeline(
    input_path: str,
    config_path: str,
    output_path: str,
    logger: logging.Logger,
) -> dict:
    """
    Execute the full batch ML pipeline.

    Steps
    -----
    1. Load & validate config → set RNG seed.
    2. Load & validate CSV data.
    3. Compute rolling mean; drop warm-up NaN rows.
    4. Generate binary signals.
    5. Compute and return success metrics.

    Args:
        input_path: Path to the input CSV.
        config_path: Path to config.yaml.
        output_path: Destination for metrics.json (used for error writes).
        logger: Configured Logger instance.

    Returns:
        Success metrics dict on completion.

    Raises:
        Any exception that should terminate the pipeline with a non-zero exit.
    """
    start_time = time.perf_counter()
    version = "unknown"

    # ── Step 1: Config ────────────────────────────────────────────────────
    logger.info("Loading config from: %s", config_path)
    config = load_config(config_path)
    logger.info("Config loaded: %s", config)

    validate_config(config)
    logger.info("Config validated. Keys present: %s", REQUIRED_CONFIG_KEYS)

    version = str(config["version"])
    window: int = int(config["window"])
    seed: int = int(config["seed"])

    np.random.seed(seed)
    logger.info("RNG seed set: seed=%d", seed)

    # ── Step 2: Data ──────────────────────────────────────────────────────
    logger.info("Loading input data from: %s", input_path)
    df = load_data(input_path)
    logger.info("Rows loaded: %d  |  Columns: %s", len(df), list(df.columns))

    close: pd.Series = df[CLOSE_COLUMN].astype(float)

    # ── Step 3: Rolling mean ──────────────────────────────────────────────
    logger.info(
        "Computing rolling mean  |  window=%d  |  NaN strategy=drop warm-up rows",
        window,
    )
    rolling_mean = compute_rolling_mean(close, window)

    # Drop rows where rolling mean is undefined (first window-1 rows)
    valid_mask = rolling_mean.notna()
    close_valid = close[valid_mask]
    rolling_mean_valid = rolling_mean[valid_mask]
    rows_dropped = int((~valid_mask).sum())
    logger.info(
        "NaN warm-up rows dropped: %d  |  Rows remaining: %d",
        rows_dropped,
        len(close_valid),
    )

    # ── Step 4: Signal generation ─────────────────────────────────────────
    logger.info("Generating binary signals  |  rule: signal=1 if close > rolling_mean")
    signals = generate_signals(close_valid, rolling_mean_valid)
    rows_processed = len(signals)
    signal_rate = float(signals.mean())
    logger.info(
        "Signals generated  |  rows=%d  |  signal_rate=%.4f",
        rows_processed,
        signal_rate,
    )

    # ── Step 5: Metrics ───────────────────────────────────────────────────
    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    metrics = build_success_metrics(
        version=version,
        rows_processed=rows_processed,
        signal_rate=signal_rate,
        latency_ms=elapsed_ms,
        seed=seed,
    )
    logger.info("Metrics summary: %s", metrics)
    return metrics


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(
        description="MLOps batch signal pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """
    Pipeline entry point.

    Guarantees:
    - metrics.json is always written (success or failure).
    - Exit code 0 on success, 1 on any failure.
    - All exceptions are caught, logged, and surface as structured errors.
    """
    args = parse_args()
    logger = configure_logging(args.log_file)

    logger.info("=" * 60)
    logger.info("Job started  |  pipeline=signal-batch  |  version=run.py")
    logger.info("Args: input=%s  config=%s  output=%s  log=%s",
                args.input, args.config, args.output, args.log_file)
    logger.info("=" * 60)

    version = "unknown"

    try:
        metrics = run_pipeline(
            input_path=args.input,
            config_path=args.config,
            output_path=args.output,
            logger=logger,
        )
        # Capture version for potential error fallback (already set in pipeline)
        version = metrics.get("version", "unknown")

        write_metrics(metrics, args.output)
        logger.info("Metrics written to: %s", args.output)
        logger.info("Job completed successfully. status=success")
        logger.info("=" * 60)

        # Print metrics to stdout (required by Docker evaluator)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except (FileNotFoundError, ValueError, KeyError) as exc:
        error_msg = str(exc)
        logger.error("Pipeline failed: %s", error_msg, exc_info=True)

        error_metrics = build_error_metrics(version=version, error_message=error_msg)
        write_metrics(error_metrics, args.output)
        logger.error("Error metrics written to: %s", args.output)
        logger.info("Job ended with status=error")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)

    except Exception as exc:  # pylint: disable=broad-except
        # Catch-all for unexpected runtime errors — never let the job
        # terminate without writing metrics.json.
        error_msg = f"Unexpected error: {exc}"
        logger.critical("Unhandled exception: %s", error_msg, exc_info=True)

        error_metrics = build_error_metrics(version=version, error_message=error_msg)
        write_metrics(error_metrics, args.output)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()