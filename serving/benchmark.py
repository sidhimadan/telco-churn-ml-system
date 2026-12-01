"""Three fixed loopback HTTP experiments; no datasets, fitting or model loading.

Run: conda run -n telco-churn python -m serving.benchmark
Use --output-dir for an explicitly separate run; existing outputs are protected.
"""

import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import httpx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

from serving.schemas import CustomerRequest, PredictionResponse


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = [("A", 1), ("B", 5), ("C", 10)]
WARMUP_REQUESTS = 50
MEASURED_REQUESTS = 1000
DEADLINE_SECONDS = 10.0
POLL_INTERVAL_SECONDS = 0.1
RESULT_NAMES = ["benchmark_summary.csv", "benchmark_requests.csv", "benchmark_metadata.json"]
FIGURE_NAMES = ["benchmark_latency.png", "benchmark_throughput.png"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_synthetic_workload() -> list[dict]:
    """A 20-slot cycle: 18 ordinary requests, one missing and one unseen case.

    Ten handwritten profiles, no customer identifiers. The first two ordinary
    profiles appear three times/cycle; the other six appear twice/cycle.
    """
    base = {
        "tenure": 12, "MonthlyCharges": 65.0, "TotalCharges": "780.0",
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    }
    no_internet = {name: "No internet service" for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                                           "TechSupport", "StreamingTV", "StreamingMovies"]}
    profiles = [
        base,
        {**base, **no_internet, "tenure": 1, "MonthlyCharges": 29.5, "TotalCharges": 29.5,
         "InternetService": "No", "Partner": "No", "PaymentMethod": "Mailed check"},
        {**base, "tenure": 6, "MonthlyCharges": 92.0, "TotalCharges": 552.0, "InternetService": "Fiber optic",
         "OnlineSecurity": "No", "TechSupport": "No", "StreamingTV": "Yes", "MultipleLines": "Yes"},
        {**base, "tenure": 24, "MonthlyCharges": 76.0, "TotalCharges": 1824.0, "Contract": "One year",
         "Dependents": "Yes", "OnlineBackup": "Yes", "PaymentMethod": "Bank transfer (automatic)"},
        {**base, "tenure": 48, "MonthlyCharges": 85.0, "TotalCharges": 4080.0, "InternetService": "Fiber optic",
         "Contract": "Two year", "PaymentMethod": "Credit card (automatic)", "DeviceProtection": "Yes"},
        {**base, **no_internet, "tenure": 60, "MonthlyCharges": 25.0, "TotalCharges": 1500.0,
         "InternetService": "No", "Contract": "Two year", "PaperlessBilling": "No"},
        {**base, "tenure": 36, "MonthlyCharges": 45.0, "TotalCharges": 1620.0, "PhoneService": "No",
         "MultipleLines": "No phone service", "Contract": "One year", "PaperlessBilling": "No"},
        {**base, "tenure": 72, "MonthlyCharges": 110.0, "TotalCharges": 7920.0, "SeniorCitizen": 1,
         "InternetService": "Fiber optic", "Contract": "Two year", "Dependents": "Yes",
         "StreamingTV": "Yes", "StreamingMovies": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes"},
        {**base, "tenure": 0, "MonthlyCharges": None, "TotalCharges": " ", "Partner": None, "SeniorCitizen": None},
        {**base, "Contract": "Unseen synthetic contract", "PaymentMethod": "Unseen synthetic payment"},
    ]
    for profile in profiles:
        CustomerRequest.model_validate(profile)
        if "customerID" in profile:
            raise ValueError("Benchmark workload must not include customer identifiers.")
    return [profiles[index % 8] for index in range(18)] + profiles[8:]


def validate_benchmark_config(warmup_requests: int, measured_requests: int, concurrency: int, timeout_seconds: float) -> None:
    if any(type(value) is not int for value in (warmup_requests, measured_requests, concurrency)):
        raise ValueError("Request counts and concurrency must be integers, not booleans.")
    if warmup_requests < 0 or measured_requests <= 0 or not 1 <= concurrency <= measured_requests:
        raise ValueError("Invalid request counts or concurrency.")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("The request deadline must be finite and positive.")


def validate_prediction_response(response: httpx.Response, metadata: dict) -> str | None:
    """No raw response content or exception message escapes this validator."""
    if response.status_code != 200:
        return "http_error"
    try:
        body = response.json()
        if not isinstance(body, dict) or set(body) != set(PredictionResponse.model_fields):
            return "invalid_response"
        result = PredictionResponse.model_validate(body, strict=True)
        if type(body["churn_prediction"]) is not int:
            return "invalid_response"
        if result.decision_threshold != metadata["threshold"] or result.model_version != metadata["model_version"]:
            return "invalid_response"
        predicted = int(result.churn_probability_score >= metadata["threshold"])
        if (result.churn_prediction != predicted or result.churn_label != ("Yes" if predicted else "No")
                or result.probability_calibrated is not False or result.customerID is not None):
            return "invalid_response"
    except (ValueError, TypeError, KeyError):
        return "invalid_response"
    return None


def verify_request_accounting(records: list[dict], expected_count: int) -> None:
    if len(records) != expected_count or any(type(row["request_index"]) is not int for row in records):
        raise ValueError("Incomplete benchmark request accounting.")
    if sorted(row["request_index"] for row in records) != list(range(expected_count)):
        raise ValueError("Request indices must be unique and cover the complete phase.")


async def run_phase(client: httpx.AsyncClient, workload: list[dict], request_count: int,
                    concurrency: int, metadata: dict, timeout_seconds: float = DEADLINE_SECONDS) -> tuple[list[dict], float]:
    """Only C worker tasks exist; the FIFO contains indices, not request tasks.

    Per-request timing includes HTTPX JSON serialization through complete body
    retrieval, but excludes worker-queue wait and subsequent response validation.
    Phase elapsed time includes scheduling and response-validation overhead.
    """
    validate_benchmark_config(0, request_count, concurrency, timeout_seconds)
    if not workload or client.base_url.host != "127.0.0.1" or client.base_url.scheme != "http":
        raise ValueError("A nonempty workload and loopback-only HTTP client are required.")
    queue = asyncio.Queue()
    for index in range(request_count):
        queue.put_nowait(index)
    results = [None] * request_count

    async def worker():
        while True:
            try:
                index = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            payload = workload[index % len(workload)]
            row = {"request_index": index, "http_status": None, "success": False,
                   "timeout": False, "error_category": None}
            response = None
            started = perf_counter()
            try:
                async with asyncio.timeout(timeout_seconds):
                    response = await client.post("/predict", json=payload)
            except (TimeoutError, httpx.TimeoutException):
                row.update(timeout=True, error_category="timeout")
            except httpx.RequestError:
                row["error_category"] = "transport_error"
            finished = perf_counter()
            row["latency_ms"] = (finished - started) * 1000
            if response is not None:
                row["http_status"] = response.status_code
                row["error_category"] = validate_prediction_response(response, metadata)
                row["success"] = row["error_category"] is None
            results[index] = row
            queue.task_done()

    tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
    started = perf_counter()
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    elapsed = perf_counter() - started
    if any(row is None for row in results):
        raise ValueError("Worker execution left missing request outcomes.")
    verify_request_accounting(results, request_count)
    return results, elapsed


def _latency_statistics(values: list[float], prefix: str) -> dict:
    names = ["min", "mean", "std", "p50", "p95", "p99", "max"]
    if not values:
        return {f"{prefix}_{name}_ms": None for name in names}
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("Request durations must be finite and nonnegative.")
    p50, p95, p99 = np.percentile(array, [50, 95, 99], method="linear")
    statistics = [array.min(), array.mean(), array.std(ddof=0), p50, p95, p99, array.max()]
    return {f"{prefix}_{name}_ms": float(value) for name, value in zip(names, statistics)}


def summarize_requests(records: list[dict], elapsed_seconds: float) -> dict:
    if not records or not np.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("Nonempty outcomes and positive finite elapsed time are required.")
    verify_request_accounting(records, len(records))
    successful = [row["latency_ms"] for row in records if row["success"]]
    failed = [row["latency_ms"] for row in records if not row["success"]]
    statuses, categories = {}, {}
    for row in records:
        if row["http_status"] is not None:
            key = str(row["http_status"])
            statuses[key] = statuses.get(key, 0) + 1
        if row["error_category"] is not None:
            key = row["error_category"]
            categories[key] = categories.get(key, 0) + 1
    return {
        "attempted_requests": len(records), "successful_requests": len(successful), "failed_requests": len(failed),
        "timeout_count": sum(row["timeout"] for row in records), "error_rate": len(failed) / len(records),
        "elapsed_seconds": elapsed_seconds, "successful_predictions_per_second": len(successful) / elapsed_seconds,
        "attempted_requests_per_second": len(records) / elapsed_seconds,
        "http_status_distribution_json": json.dumps(statuses, sort_keys=True),
        "failure_categories_json": json.dumps(categories, sort_keys=True),
        **_latency_statistics(successful, "latency"), **_latency_statistics(failed, "failed_latency"),
    }


def add_relative_comparisons(summary: pd.DataFrame) -> pd.DataFrame:
    """Relative efficiency is not CPU utilization. Missing denominators stay null."""
    summary = summary.copy()
    sequential = summary.loc[summary["concurrency"].eq(1)]
    if len(sequential) != 1:
        raise ValueError("Exactly one sequential reference scenario is required.")
    baseline = sequential.iloc[0]
    throughput, p95 = baseline["successful_predictions_per_second"], baseline["latency_p95_ms"]
    valid_throughput = pd.notna(throughput) and np.isfinite(throughput) and throughput > 0
    valid_p95 = pd.notna(p95) and np.isfinite(p95) and p95 > 0
    summary["throughput_speedup"] = summary["successful_predictions_per_second"] / throughput if valid_throughput else np.nan
    summary["scaling_efficiency_percent"] = summary["throughput_speedup"] / summary["concurrency"] * 100
    summary["p95_latency_change_percent"] = (summary["latency_p95_ms"] - p95) / p95 * 100 if valid_p95 else np.nan
    return summary


async def _run_scenario(base_url: str, workload: list[dict], metadata: dict, scenario: str, concurrency: int,
                        warmup_reports: list[dict]) -> tuple[list[dict], dict]:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency, keepalive_expiry=None)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=httpx.Timeout(DEADLINE_SECONDS),
                                 trust_env=False, follow_redirects=False, http2=False) as client:
        warmup, elapsed = await run_phase(client, workload, WARMUP_REQUESTS, concurrency, metadata)
        warm_summary = summarize_requests(warmup, elapsed)
        warmup_reports.append({"scenario": scenario, "concurrency": concurrency,
                               **{key: warm_summary[key] for key in ["attempted_requests", "successful_requests", "failed_requests",
                                                                    "timeout_count", "http_status_distribution_json", "failure_categories_json"]}})
        if warm_summary["failed_requests"]:
            raise RuntimeError(f"Scenario {scenario} warm-up failed; its measured phase was not started.")
        print(f"Scenario {scenario}: all 50 warm-up requests passed; measuring 1000 requests at concurrency {concurrency}.", flush=True)
        records, elapsed = await run_phase(client, workload, MEASURED_REQUESTS, concurrency, metadata)
    verify_request_accounting(records, MEASURED_REQUESTS)
    for row in records:
        row.update(scenario=scenario, concurrency=concurrency)
    return records, {"scenario": scenario, "concurrency": concurrency, **summarize_requests(records, elapsed)}


def _listener_closed(port: int) -> bool:
    with socket.socket() as connection:
        connection.settimeout(0.2)
        return connection.connect_ex(("127.0.0.1", port)) != 0


def _stop_owned_process(process: subprocess.Popen) -> dict:
    forced_kill = False
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            forced_kill = True
            process.kill()
            process.wait(timeout=5)
    return {"exit_code": process.returncode, "process_stopped": process.poll() is not None, "forced_kill": forced_kill}


@contextmanager
def managed_local_server(port: int = 8000, expected_metadata: dict | None = None, state: dict | None = None):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid local server port.")
    # Reject occupied ports. Do not attach to or terminate unrelated services.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            raise RuntimeError("Benchmark port is occupied; no server was launched.") from None
    base_url = f"http://127.0.0.1:{port}"
    state = {} if state is None else state
    state.update(base_url=base_url, readiness_poll_interval_seconds=POLL_INTERVAL_SECONDS,
                 startup_readiness_seconds=None, shutdown=None)
    with TemporaryDirectory(prefix="telco-benchmark-log-") as temporary:
        log_path = Path(temporary) / "server.log"
        with log_path.open("w+", encoding="utf-8") as logs:
            command = [sys.executable, "-m", "uvicorn", "serving.app:app", "--host", "127.0.0.1", "--port", str(port),
                       "--workers", "1", "--no-access-log"]
            with httpx.Client(base_url=base_url, timeout=1.0, trust_env=False, follow_redirects=False) as health_client:
                started = perf_counter()
                process = subprocess.Popen(command, cwd=ROOT, stdout=logs, stderr=subprocess.STDOUT)
                try:
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError("Owned Uvicorn process exited before readiness.")
                        if perf_counter() - started > 30:
                            raise RuntimeError("Owned Uvicorn readiness timed out.")
                        # Confirm this child bound the port before sending even
                        # health traffic. This closes the preflight bind race.
                        # A separate read handle must not move the child's shared
                        # stdout file offset while it is still writing.
                        if f"Uvicorn running on http://127.0.0.1:{port}" not in log_path.read_text(encoding="utf-8", errors="replace"):
                            sleep(POLL_INTERVAL_SECONDS)
                            continue
                        try:
                            health = health_client.get("/health")
                        except httpx.RequestError:
                            sleep(POLL_INTERVAL_SECONDS)
                            continue
                        body = health.json()
                        if (health.status_code != 200 or body.get("status") != "ready" or body.get("model_ready") is not True
                                or (expected_metadata is not None and (body.get("model") != expected_metadata["model"]
                                                                     or body.get("model_version") != expected_metadata["model_version"]))):
                            raise RuntimeError("Owned server did not report the expected ready model.")
                        state["startup_readiness_seconds"] = perf_counter() - started
                        state["owned_listen_confirmed"] = True
                        health_client.close()
                        yield state
                        break
                finally:
                    state["shutdown"] = {**_stop_owned_process(process), "listener_closed": _listener_closed(port)}
                    logs.flush()
                    logs.seek(0)
                    state["ready_log_events"] = logs.read().count("model_startup status=ready")
                    if not state["shutdown"]["process_stopped"] or not state["shutdown"]["listener_closed"]:
                        raise RuntimeError("Owned server cleanup could not be verified.")


def _protected_hashes() -> dict:
    paths = [path for directory in ["serving", "src", "tests", "results", "artifacts", "notebooks", ".vscode"]
             for path in (ROOT / directory).rglob("*") if path.is_file() and "__pycache__" not in path.parts]
    paths += [ROOT / name for name in ["requirements.txt", "README.md", ".gitignore", "data/fetch_data.py"] if (ROOT / name).is_file()]
    return {path.relative_to(ROOT).as_posix(): _sha256(path) for path in sorted(paths)}


def _environment() -> dict:
    packages = ["httpx", "numpy", "pandas", "fastapi", "pydantic", "starlette", "uvicorn", "scikit-learn",
                "joblib", "matplotlib", "psutil", "threadpoolctl"]
    def hardware(function):
        try:
            return function()
        except (OSError, AttributeError, NotImplementedError, psutil.Error):
            return None
    return {
        "python": platform.python_version(), "packages": {name: version(name) for name in packages},
        "operating_system": {"system": platform.system(), "release": platform.release()},
        "processor": platform.processor() or None, "architecture": platform.machine(),
        "logical_cpu_count": os.cpu_count(), "physical_cpu_count": hardware(lambda: psutil.cpu_count(logical=False)),
        "total_memory_bytes": hardware(lambda: psutil.virtual_memory().total),
        "available_memory_bytes_at_start": hardware(lambda: psutil.virtual_memory().available),
        "native_thread_settings": "Inherited, not modified; no CPU utilization measurement was performed.",
    }


def save_benchmark_figures(summary: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{row.scenario}: concurrency {row.concurrency}" for row in summary.itertuples()]
    with plt.rc_context({"font.size": 10, "axes.grid": True}):
        fig, axis = plt.subplots(figsize=(10, 6), layout="constrained")
        x = np.arange(len(summary))
        for offset, percentile in zip([-0.25, 0, 0.25], [50, 95, 99]):
            bars = axis.bar(x + offset, summary[f"latency_p{percentile}_ms"], width=0.25, label=f"p{percentile}")
            axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        axis.set_xticks(x, labels)
        axis.set(xlabel="Scenario", ylabel="Successful-request HTTP latency (ms)",
                 title="Loopback HTTP latency — valid successful responses only")
        axis.legend()
        axis.margins(y=0.15)
        fig.savefig(output_dir / FIGURE_NAMES[0], dpi=300, bbox_inches="tight")
        plt.close(fig)
        fig, axis = plt.subplots(figsize=(10, 6), layout="constrained")
        bars = axis.bar(labels, summary["successful_predictions_per_second"], color=["#4477aa", "#66aacc", "#228833"])
        axis.bar_label(bars, labels=[f"{row.successful_predictions_per_second:.2f}/s\nFailures: {row.failed_requests}/{row.attempted_requests}"
                                     for row in summary.itertuples()], padding=5)
        axis.set(xlabel="Scenario", ylabel="Valid successful predictions/second",
                 title="Loopback HTTP throughput — one Uvicorn worker")
        axis.margins(y=0.25)
        fig.savefig(output_dir / FIGURE_NAMES[1], dpi=300, bbox_inches="tight")
        plt.close(fig)


def _write_outputs(output_dir: Path, summary: pd.DataFrame, requests: list[dict], metadata: dict) -> None:
    """Stage complete files; never overwrite existing outputs or leave partial publication."""
    with TemporaryDirectory(prefix="telco-benchmark-results-") as temporary:
        stage = Path(temporary)
        if summary.empty and not len(summary.columns):
            summary = pd.DataFrame(columns=["scenario", "concurrency", "attempted_requests", "successful_requests", "failed_requests"])
        summary.to_csv(stage / RESULT_NAMES[0], index=False)
        frame = pd.DataFrame(requests, columns=["scenario", "concurrency", "request_index", "http_status", "success",
                                                "timeout", "error_category", "latency_ms"])
        if "http_status" in frame:
            frame["http_status"] = frame["http_status"].astype("Int64")
        frame.to_csv(stage / RESULT_NAMES[1], index=False)
        (stage / RESULT_NAMES[2]).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        relative_paths = list(RESULT_NAMES)
        if metadata["execution_status"] == "complete":
            save_benchmark_figures(summary, stage / "figures")
            relative_paths += [f"figures/{name}" for name in FIGURE_NAMES]
        published = []
        try:
            for relative in relative_paths:
                destination = output_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as target:
                    published.append(destination)
                    target.write((stage / relative).read_bytes())
        except BaseException:
            for path in reversed(published):
                path.unlink()
            raise


def run_benchmark(output_dir: Path | None = None) -> dict:
    output_dir = ROOT / "results" if output_dir is None else Path(output_dir)
    destinations = [output_dir / name for name in RESULT_NAMES] + [output_dir / "figures" / name for name in FIGURE_NAMES]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Benchmark outputs already exist; refusing to overwrite or start another run.")
    before = _protected_hashes()
    artifact_path = ROOT / "artifacts/model_pipeline.joblib"
    model_metadata = json.loads((ROOT / "artifacts/model_metadata.json").read_text())
    if _sha256(artifact_path) != model_metadata["artifact_sha256"] or artifact_path.stat().st_size != model_metadata["artifact_size_bytes"]:
        raise ValueError("Production artifact integrity check failed; no server was launched.")
    workload = build_synthetic_workload()
    canonical = json.dumps([workload[index % 20] for index in range(MEASURED_REQUESTS)], sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode()
    for _, concurrency in SCENARIOS:
        validate_benchmark_config(WARMUP_REQUESTS, MEASURED_REQUESTS, concurrency, DEADLINE_SECONDS)
    metadata = {
        "execution_status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduction_command": "conda run -n telco-churn python -m serving.benchmark", "environment": _environment(),
        "artifact": {"model": model_metadata["model"], "model_version": model_metadata["model_version"],
                     "threshold": model_metadata["threshold"], "size_bytes": artifact_path.stat().st_size,
                     "sha256": model_metadata["artifact_sha256"]},
        "configuration": {"host": "127.0.0.1", "port": 8000, "workers": 1, "reload": False,
                          "scenario_order": [name for name, _ in SCENARIOS], "concurrency": [value for _, value in SCENARIOS],
                          "warmup_requests_per_scenario": WARMUP_REQUESTS, "measured_requests_per_scenario": MEASURED_REQUESTS,
                          "overall_request_deadline_seconds": DEADLINE_SECONDS, "deadline_is_production_sla": False,
                          "httpx_phase_timeout_seconds": DEADLINE_SECONDS, "http_version": "HTTP/1.1",
                          "connection_policy": "Fresh pool per scenario, reused for warm-up and measurement; both connection limits equal concurrency, no keepalive expiry.",
                          "automatic_retries": False, "environment_proxies": False, "follow_redirects": False,
                          "logging": "Existing application logging enabled; Uvicorn access logs disabled. Server stdout/stderr use a temporary file removed after shutdown."},
        "workload": {"handwritten_profiles": 10, "cycle_length": 20, "ordinary_requests_per_scenario": 900,
                     "missing_value_requests_per_scenario": 50, "unseen_category_requests_per_scenario": 50,
                     "mapping": "request_index modulo 20; slots 0-17 ordinary, 18 missing, 19 unseen. Same mapping in all scenarios.",
                     "measured_sequence_sha256": hashlib.sha256(canonical).hexdigest(),
                     "fingerprint_method": "SHA-256 of compact, sorted-key JSON for the 1000 logical payloads; no payloads saved.",
                     "customer_identifiers_included": False, "real_customer_records_accessed": False},
        "measurement": {"request_latency": "perf_counter immediately before client.post until complete body retrieval or failure; includes client serialization and pool acquisition, excludes benchmark queue wait and subsequent response validation.",
                        "phase_elapsed": "Before worker dispatch until all outcomes and response validations complete; excludes warm-up, startup, result writing and plotting.",
                        "percentiles": "Valid successful responses only; numpy.percentile(method='linear'). Failed durations summarized separately.",
                        "standard_deviation": "Population, ddof=0", "latency_unit": "milliseconds",
                        "scaling_efficiency": "Throughput speedup / concurrency * 100; not CPU utilization."},
        "warmup_results": [], "server": None,
        "protected_files_before_sha256": before,
        "limitations": ["Synthetic mix is not observed telecom traffic.", "Client/server share hardware.",
                        "Fixed A/B/C order; caches, thermal state and background work may affect results.",
                        "Closed-loop, no fixed arrival-rate load or maximum sustainable-capacity claim.",
                        "One run per scenario; no statistical superiority established.",
                        "Loopback excludes remote networks, authentication, proxies and production infrastructure.",
                        "Client concurrency is not CPU utilization or server thread count; timed-out server work may continue briefly.",
                        "Observed startup includes polling delay and warm filesystem caches, not isolated deserialization time.",
                        "No externally established production SLA or monitoring alert thresholds."],
    }
    requests, summaries = [], []
    failure = None
    server_state = {}
    metadata["server"] = server_state
    try:
        with managed_local_server(expected_metadata=model_metadata, state=server_state) as server:
            print(f"Observed startup readiness: {server['startup_readiness_seconds']:.6f} seconds.", flush=True)
            for scenario, concurrency in SCENARIOS:
                records, summary = asyncio.run(_run_scenario(server["base_url"], workload, model_metadata, scenario,
                                                             concurrency, metadata["warmup_results"]))
                requests.extend(records)
                summaries.append(summary)
                print(f"Scenario {scenario} complete: {summary['successful_requests']}/1000 valid predictions; elapsed {summary['elapsed_seconds']:.3f}s.", flush=True)
        metadata["execution_status"] = "complete"
    except BaseException as error:
        failure = error
        metadata.update(execution_status="failed", failure_category=type(error).__name__,
                        incomplete_scenarios=[name for name, _ in SCENARIOS if name not in [row["scenario"] for row in summaries]])
    finally:
        changed = [relative for relative, fingerprint in before.items()
                   if not (ROOT / relative).is_file() or _sha256(ROOT / relative) != fingerprint]
        metadata["preservation"] = {"protected_files_checked": len(before), "changed_files": changed,
                                     "all_protected_files_unchanged": not changed,
                                     "artifact_sha256_after": _sha256(artifact_path),
                                     "artifact_checksum_matched": _sha256(artifact_path) == model_metadata["artifact_sha256"]}
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if changed:
            metadata["execution_status"] = "failed"
            failure = RuntimeError("Protected project files changed during benchmark execution.")
    summary_frame = pd.DataFrame(summaries)
    if not summary_frame.empty:
        summary_frame = add_relative_comparisons(summary_frame)
    metadata["completed_scenarios"] = [row["scenario"] for row in summaries]
    _write_outputs(output_dir, summary_frame, requests, metadata)
    if failure is not None:
        raise RuntimeError("Benchmark incomplete; consult benchmark_metadata.json. No complete-run figures were generated.") from failure
    print(summary_frame.round(6).to_string(index=False), flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    run_benchmark(parser.parse_args().output_dir)
