"""Benchmark mechanics only: mocked HTTP outcomes and temporary output files."""

import asyncio
from collections import Counter
import json
from pathlib import Path
import subprocess
from unittest.mock import MagicMock

import httpx
import numpy as np
import pandas as pd
import pytest

import serving.benchmark as benchmark


@pytest.fixture
def metadata():
    return json.loads((benchmark.ROOT / "artifacts/model_metadata.json").read_text())


def valid_body(metadata):
    score = 0.6
    predicted = int(score >= metadata["threshold"])
    return {"customerID": None, "churn_probability_score": score, "churn_prediction": predicted,
            "churn_label": "Yes" if predicted else "No", "decision_threshold": metadata["threshold"],
            "model_version": metadata["model_version"], "probability_calibrated": False}


def outcome(index, latency=1.0, success=True, category=None, status=200, timeout=False):
    return {"request_index": index, "latency_ms": latency, "success": success,
            "error_category": category, "http_status": status, "timeout": timeout}


def test_hand_checkable_latency_throughput_and_error_rate():
    rows = [outcome(index, latency=index + 1) for index in range(5)]
    rows += [outcome(5, 50, False, "http_error", 500), outcome(6, 100, False, "timeout", None, True)]
    result = benchmark.summarize_requests(rows, 2.0)
    assert result["latency_min_ms"] == 1 and result["latency_max_ms"] == 5
    assert result["latency_mean_ms"] == 3 and result["latency_std_ms"] == pytest.approx(np.sqrt(2))
    assert result["latency_p50_ms"] == 3
    assert result["latency_p95_ms"] == pytest.approx(4.8)
    assert result["latency_p99_ms"] == pytest.approx(4.96)
    assert result["successful_predictions_per_second"] == 2.5
    assert result["attempted_requests_per_second"] == 3.5
    assert result["error_rate"] == 2 / 7 and result["timeout_count"] == 1
    assert result["failed_latency_mean_ms"] == 75
    assert json.loads(result["http_status_distribution_json"]) == {"200": 5, "500": 1}


def test_zero_success_and_no_failed_samples_have_null_latency_statistics():
    result = benchmark.summarize_requests([outcome(0, success=False, category="http_error", status=500)], 1)
    assert result["successful_predictions_per_second"] == 0
    assert result["latency_p95_ms"] is None and result["latency_mean_ms"] is None
    successful = benchmark.summarize_requests([outcome(0)], 1)
    assert successful["failed_latency_p95_ms"] is None
    assert successful["latency_std_ms"] == 0


def test_relative_scaling_and_tail_latency_changes():
    frame = pd.DataFrame({"concurrency": [1, 5, 10], "successful_predictions_per_second": [10, 20, 25],
                          "latency_p95_ms": [100, 200, 400]})
    result = benchmark.add_relative_comparisons(frame)
    assert result.throughput_speedup.tolist() == [1, 2, 2.5]
    assert result.scaling_efficiency_percent.tolist() == [100, 40, 25]
    assert result.p95_latency_change_percent.tolist() == [0, 100, 300]


@pytest.mark.parametrize("denominator", [0, None, np.nan])
def test_zero_or_unavailable_relative_denominators(denominator):
    frame = pd.DataFrame({"concurrency": [1, 5], "successful_predictions_per_second": [denominator, 2],
                          "latency_p95_ms": [denominator, 3]})
    result = benchmark.add_relative_comparisons(frame)
    assert result.throughput_speedup.isna().all()
    assert result.scaling_efficiency_percent.isna().all()
    assert result.p95_latency_change_percent.isna().all()


@pytest.mark.parametrize("configuration", [(-1, 1000, 1, 10), (50, 0, 1, 10), (50, 1000, 0, 10),
                                          (50, 1000, 1001, 10), (True, 1000, 1, 10),
                                          (50, 1000, 1, 0), (50, 1000, 1, float("nan"))])
def test_invalid_configuration(configuration):
    with pytest.raises(ValueError):
        benchmark.validate_benchmark_config(*configuration)


@pytest.mark.parametrize("indices", [[0, 0], [0], [0, True]])
def test_missing_or_duplicate_request_indices_rejected(indices):
    with pytest.raises(ValueError):
        benchmark.verify_request_accounting([outcome(index) for index in indices], 2)


def test_workload_composition_and_deterministic_mapping():
    workload = benchmark.build_synthetic_workload()
    assert len(workload) == 20
    assert workload == benchmark.build_synthetic_workload()
    assert not any("customerID" in item for item in workload)
    indices = [index % len(workload) for index in range(1000)]
    assert sum(index < 18 for index in indices) == 900
    assert indices.count(18) == indices.count(19) == 50
    assert workload[18]["MonthlyCharges"] is None
    assert workload[19]["Contract"] == "Unseen synthetic contract"


@pytest.mark.parametrize("concurrency", [1, 5, 10])
def test_exact_request_accounting_and_bounded_concurrency(metadata, concurrency):
    active, peak = 0, 0
    captured = []
    async def handler(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        captured.append(json.loads(request.content))
        try:
            await asyncio.sleep(0.001)
            return httpx.Response(200, json=valid_body(metadata))
        finally:
            active -= 1
    workload = benchmark.build_synthetic_workload()
    async def run():
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as client:
            return await benchmark.run_phase(client, workload, 40, concurrency, metadata)
    records, elapsed = asyncio.run(run())
    assert 1 <= peak <= concurrency and active == 0
    assert elapsed > 0 and len(records) == 40 and all(row["success"] for row in records)
    assert [row["request_index"] for row in records] == list(range(40))
    encode = lambda value: json.dumps(value, sort_keys=True)
    assert Counter(map(encode, captured)) == Counter(encode(workload[index % 20]) for index in range(40))


def test_response_schema_metadata_and_decision_checks(metadata):
    body = valid_body(metadata)
    assert benchmark.validate_prediction_response(httpx.Response(200, json=body), metadata) is None
    mutations = [{"decision_threshold": 0.5}, {"model_version": "wrong"}, {"churn_probability_score": 1.1},
                 {"churn_prediction": 0}, {"churn_label": "No"}, {"probability_calibrated": True},
                 {"customerID": "not-allowed"}, {"churn_prediction": True}]
    for mutation in mutations:
        assert benchmark.validate_prediction_response(httpx.Response(200, json={**body, **mutation}), metadata) == "invalid_response"
    missing = {key: value for key, value in body.items() if key != "probability_calibrated"}
    assert benchmark.validate_prediction_response(httpx.Response(200, json=missing), metadata) == "invalid_response"
    assert benchmark.validate_prediction_response(httpx.Response(200, content=b"not JSON"), metadata) == "invalid_response"
    assert benchmark.validate_prediction_response(httpx.Response(500), metadata) == "http_error"


def test_http_invalid_response_timeout_and_transport_failures_are_retained(metadata):
    calls = 0
    async def handler(request):
        nonlocal calls
        index = calls
        calls += 1
        if index == 0:
            raise httpx.ReadTimeout("private message", request=request)
        if index == 1:
            raise httpx.ConnectError("private message", request=request)
        if index == 2:
            return httpx.Response(503)
        if index == 3:
            return httpx.Response(200, json={})
        return httpx.Response(200, json=valid_body(metadata))
    async def run():
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as client:
            return await benchmark.run_phase(client, benchmark.build_synthetic_workload(), 5, 1, metadata)
    records, elapsed = asyncio.run(run())
    assert calls == 5
    assert [row["error_category"] for row in records] == ["timeout", "transport_error", "http_error", "invalid_response", None]
    result = benchmark.summarize_requests(records, elapsed)
    assert result["attempted_requests"] == 5 and result["failed_requests"] == 4
    assert result["timeout_count"] == 1 and result["error_rate"] == .8
    assert "private message" not in json.dumps(records)


def test_overall_asyncio_deadline_is_enforced(metadata):
    async def handler(request):
        await asyncio.sleep(0.1)
        return httpx.Response(200, json=valid_body(metadata))
    async def run():
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as client:
            return await benchmark.run_phase(client, benchmark.build_synthetic_workload(), 1, 1, metadata, timeout_seconds=.001)
    records, _ = asyncio.run(run())
    assert records[0]["timeout"] is True and records[0]["error_category"] == "timeout"


def test_warmup_failure_prevents_measured_phase(monkeypatch, metadata):
    calls = []
    async def fake_phase(*args):
        calls.append(args[2])
        return [outcome(0), outcome(1, success=False, category="http_error", status=503)], 1.0
    monkeypatch.setattr(benchmark, "run_phase", fake_phase)
    reports = []
    with pytest.raises(RuntimeError, match="warm-up failed"):
        asyncio.run(benchmark._run_scenario("http://127.0.0.1:8000", [], metadata, "A", 1, reports))
    assert calls == [50]
    assert reports[0]["failed_requests"] == 1


def test_warmup_measurements_excluded(monkeypatch, metadata):
    calls = []
    async def fake_phase(*args):
        calls.append(args[2])
        count = args[2]
        latency = 999.0 if count == 50 else 2.0
        return [outcome(index, latency) for index in range(count)], 1.0
    monkeypatch.setattr(benchmark, "run_phase", fake_phase)
    reports = []
    records, summary = asyncio.run(benchmark._run_scenario("http://127.0.0.1:8000", [], metadata, "A", 1, reports))
    assert calls == [50, 1000] and len(records) == 1000
    assert summary["latency_p95_ms"] == 2.0
    assert reports[0]["successful_requests"] == 50


class OwnedProcess:
    def __init__(self, timeouts=0):
        self.timeouts = timeouts
        self.returncode = None
        self.actions = []

    def poll(self):
        return self.returncode

    def send_signal(self, signal):
        self.actions.append("signal")

    def terminate(self):
        self.actions.append("terminate")

    def kill(self):
        self.actions.append("kill")

    def wait(self, timeout):
        if self.timeouts:
            self.timeouts -= 1
            raise subprocess.TimeoutExpired("owned", timeout)
        self.returncode = 0
        return 0


@pytest.mark.parametrize("timeouts,actions", [(0, ["signal"]), (2, ["signal", "terminate", "kill"])])
def test_owned_process_graceful_and_fallback_cleanup(timeouts, actions):
    process = OwnedProcess(timeouts)
    result = benchmark._stop_owned_process(process)
    assert process.actions == actions and result["process_stopped"]
    assert result["forced_kill"] == (timeouts == 2)


@pytest.mark.parametrize("health_status", [200, 503])
def test_managed_server_cleans_up_on_body_or_readiness_failure(monkeypatch, metadata, health_status):
    process = OwnedProcess()
    monkeypatch.setattr(benchmark.socket, "socket", MagicMock())
    def fake_start(*args, **kwargs):
        kwargs["stdout"].write("Uvicorn running on http://127.0.0.1:8000\n")
        kwargs["stdout"].flush()
        return process
    monkeypatch.setattr(benchmark.subprocess, "Popen", fake_start)
    monkeypatch.setattr(benchmark, "_listener_closed", lambda port: True)
    health = httpx.Response(health_status, json={"status": "ready", "model_ready": True,
                                      "model": metadata["model"], "model_version": metadata["model_version"]})
    fake_client = MagicMock()
    fake_client.__enter__.return_value.get.return_value = health
    monkeypatch.setattr(benchmark.httpx, "Client", lambda **kwargs: fake_client)
    state = {}
    with pytest.raises(RuntimeError):
        with benchmark.managed_local_server(expected_metadata=metadata, state=state):
            raise RuntimeError("synthetic body failure")
    assert state["shutdown"]["process_stopped"] and state["shutdown"]["listener_closed"]
    assert process.actions == ["signal"]


def test_occupied_port_never_launches_or_terminates_another_process(monkeypatch):
    fake_socket = MagicMock()
    fake_socket.__enter__.return_value.bind.side_effect = OSError("occupied")
    monkeypatch.setattr(benchmark.socket, "socket", lambda: fake_socket)
    monkeypatch.setattr(benchmark.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("Do not start a process"))
    with pytest.raises(RuntimeError, match="occupied"):
        with benchmark.managed_local_server():
            pytest.fail("Occupied port must prevent benchmark entry")


def test_output_precision_figures_and_overwrite_protection(tmp_path):
    rows = []
    requests = []
    for scenario, concurrency in benchmark.SCENARIOS:
        values = [outcome(0, 1.2345678901234567), outcome(1, 2.345678901234567)]
        rows.append({"scenario": scenario, "concurrency": concurrency, **benchmark.summarize_requests(values, 2.123456789012345)})
        requests.extend({**value, "scenario": scenario, "concurrency": concurrency} for value in values)
    summary = benchmark.add_relative_comparisons(pd.DataFrame(rows))
    metadata = {"execution_status": "complete"}
    benchmark._write_outputs(tmp_path, summary, requests, metadata)
    restored = pd.read_csv(tmp_path / "benchmark_requests.csv", converters={"latency_ms": float})
    assert restored.latency_ms.tolist() == [row["latency_ms"] for row in requests]
    from PIL import Image
    for name in benchmark.FIGURE_NAMES:
        with Image.open(tmp_path / "figures" / name) as figure:
            assert all(abs(dpi - 300) < .1 for dpi in figure.info["dpi"])
    before = (tmp_path / "benchmark_summary.csv").read_bytes()
    with pytest.raises(FileExistsError):
        benchmark._write_outputs(tmp_path, summary, requests, metadata)
    assert (tmp_path / "benchmark_summary.csv").read_bytes() == before


def test_existing_outputs_stop_before_server_start(tmp_path, monkeypatch):
    (tmp_path / "benchmark_metadata.json").write_text("existing")
    monkeypatch.setattr(benchmark, "managed_local_server", lambda **kwargs: pytest.fail("Do not start a server"))
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        benchmark.run_benchmark(tmp_path)
