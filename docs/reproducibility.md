# Reproducibility and local demonstration

This guide separates three different tasks. Running the accepted artifact is not the same as repeating experiments or reconstructing the historical training-only model. Do not delete accepted artifacts/results to make a command run.

All commands assume the repository root and the activated `telco-churn` environment unless stated otherwise. No production training, final test evaluation, benchmark or monitoring experiment was repeated during documentation. The separately approved consolidated regression result is recorded in the [submission checklist](submission_checklist.md).

## Environment and evidence status

The tested platform is macOS with Conda environment `telco-churn` and **Python 3.12.11**. The documentation audit confirmed that all 70 installed versions match [requirements.txt](../requirements.txt). Relevant pins include Scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, joblib 1.6.0, FastAPI 0.165.0, Pydantic 2.14.4, Uvicorn 0.55.0, HTTPX 0.29.0, Starlette 1.10.0 and Pytest 9.2.0.

For a new environment only:

```bash
conda create -n telco-churn python=3.12.11
conda activate telco-churn
python -m pip install -r requirements.txt
python -m pip check
```

Environment setup was completed previously. The independent clean archive checkout reused that compatible environment; a fresh-environment installation remains unverified. The requirements include platform-oriented notebook/development packages; cross-platform installation is not certified. Keep exact Python and dependency versions for artifact compatibility. Preserve source-file line endings: runtime checks compare source bytes, not just semantic equivalence.

The earlier ten-file publication discrepancy is **resolved**, as recorded in the [checklist](submission_checklist.md#public-main-discrepancies). Public verification and independent clean archive checkout inference passed at technical implementation commit **26608684f4b5f6cbbd08a0eaa6a208e0515e6bfe**. The technical implementation is permanently frozen for this assignment.

With a working Git installation, a checkout pinned to that verified commit can be obtained as follows. This Git-clone recipe was not executed in the Codex environment; the completed verification used the official GitHub archive instead:

```bash
git clone https://github.com/sidhimadan/telco-churn-ml-system.git
cd telco-churn-ml-system
git checkout --detach 26608684f4b5f6cbbd08a0eaa6a208e0515e6bfe
```

| Command or workflow | Evidence status |
|---|---|
| Original five-model training/validation, threshold analysis and final evaluation | Previously executed and accepted; structured records are retained. |
| Independent artifact verification and live HTTP smoke checks | Previously executed and accepted. |
| Default benchmark and monitoring demonstrations | Previously executed and accepted; do not repeat merely to read results. |
| Consolidated regression command | Documentation-phase run; actual outcome is in the checklist. |
| Alternative-directory workflows B and C below | Source-inspected recipes; not executed during documentation. |
| Public repository verification and independent clean archive checkout inference | Executed and accepted at the verified commit; details below. |
| Fresh-environment installation and actual API screenshots | Still unverified/pending; not established by archive checkout verification. |

Inspection of a function signature is not an execution result. In particular, the alternative historical workflow below is not a newly verified full-pipeline run.

### Accepted publication and clean archive verification

The read-only public repository check confirmed unauthenticated access and the expected commit **26608684f4b5f6cbbd08a0eaa6a208e0515e6bfe**: **64/64 files matched**, with **zero missing files and zero content discrepancies**. All **57 relative documentation links** resolved, and the Mermaid diagram rendered successfully on GitHub. These results describe that commit before the present documentation-only status correction.

Git was unavailable in the Codex execution environment because its macOS developer toolchain was unavailable. The verification therefore downloaded the official GitHub archive for the exact commit from:

```text
https://codeload.github.com/sidhimadan/telco-churn-ml-system/zip/26608684f4b5f6cbbd08a0eaa6a208e0515e6bfe
```

This was a **clean archive checkout, not a Git clone**. It was extracted into a separate temporary directory outside the original project; no original project files were copied into it. All **64 downloaded files matched public Git blob hashes** before execution.

| Verification | Accepted observed result |
|---|---|
| Environment | Existing compatible `telco-churn` Conda environment reused; Python 3.12.11 and all 70 pinned dependencies matched. No installation or upgrade. |
| Import isolation | Project imports resolved inside the temporary checkout, with inherited `PYTHONPATH`/`PYTHONHOME` removed. Training and threshold-analysis modules were not imported. |
| Dataset and notebook | Raw dataset absent; no dataset download, notebook execution, fitting or model reconstruction. |
| Artifact command | `python -m src.verify_artifact` passed from the checkout; four synthetic records succeeded, fitted parameters unchanged, no warnings. |
| Artifact contract | Version 1.0.0; 19 raw predictors and 46 transformed features; exact threshold 0.3740078870345785; checksum matched metadata. |
| Live service | Owned Uvicorn process on `127.0.0.1:8765`, checked available before startup; one worker, no reload, access logging disabled. |
| Health | HTTP 200; ready, model `logistic_balanced`, version 1.0.0. |
| Synthetic prediction | Complete documented `demo-001` request returned HTTP 200; score **0.4602501781327919**, absolute difference **0.0** from the accepted score, within `1e-12`. Prediction 1, label Yes, exact metadata threshold and version matched; `probability_calibrated=false`. |
| Invalid request | `{"tenure":12}` returned HTTP 422 with sanitized required-field validation errors. |
| Swagger and OpenAPI | Both HTTP 200; Swagger HTML referenced `/openapi.json`; OpenAPI 3.1.0 exposed the expected endpoints, 19 required predictors, optional customerID and forbidden extra fields. |
| Cleanup | Owned server stopped and listener closed; temporary checkout removed. |
| Preservation | All 64 checkout files stayed unchanged during inference; all **67 original non-cache files remained unchanged** during that verification. |

The artifact SHA-256 was `adc9d0bc716f9a23fdb60e8d42b86c5c875647ee17646cb7fc8f9e02fc321275`. Integrity does not establish authenticity: trusted joblib loading is still required. This was a small inference smoke verification, not another benchmark, regression suite, held-out evaluation or monitoring experiment. No execution warnings occurred.

This establishes checkout portability **using an existing compatible environment**. It does not establish fresh-environment installation, a tested Git clone, cross-platform compatibility or screenshot capture. No service or technical workflow was rerun for the present documentation-only status correction.

## Dataset ingestion and identity

Workflow A does not need a dataset. Workflows B/C, monitoring reproduction and real-dataset integration tests do.

If `data/telco_churn.csv` is absent in a clean checkout (it is intentionally not published):

```bash
python data/fetch_data.py
```

Do not rerun ingestion over the accepted local CSV without intending to replace it: the script does not have an existing-file guard. It reads the original 21-column IBM CSV from a mutable upstream `master` URL, then serializes it with pandas. The accepted checksum refers to that **local serialized CSV**, not necessarily the upstream HTTP bytes. Use the provided ingestion script rather than manually renaming a downloaded file.

A read-only fingerprint check:

```bash
python - <<'PY'
from pathlib import Path
import hashlib

expected = "a0ea74c48c1063be89a73ce3fb868593604c0129f2bf581934f04983d728b3b5"
actual = hashlib.sha256(Path("data/telco_churn.csv").read_bytes()).hexdigest()
assert actual == expected, "Dataset fingerprint mismatch; investigate instead of changing expectations."
print(actual)
PY
```

The fixed shuffled, stratified split preserves CSV order: `test_size=0.30`, then `test_size=0.50` on the temporary population, both with `random_state=42`. The first second-stage return is validation; the second is test. Counts are 4,930 / 1,056 / 1,057. Ordered identifier fingerprints are:

```text
Training:   357b39753dbed13f954725e78d5992ad5c92ac060900793217becbb04d6d8cd4
Validation: 8054b0609b46f180971ca6dfd30176f7a466a95f90cdb9604edad143345c23c2
Test:       d5e32f5ec6361c0727bc7cf979df5e4480b1e86c42279ace42c4fb113d959f23
```

Splitting and numerical/category validation are provided by [the data pipeline](../src/data_pipeline.py); no model parameters are learned during splitting. Missing or mismatching inputs must not be silently substituted.

### Optional EDA

Open [the saved notebook](../notebooks/01_exploratory_analysis.ipynb) in VS Code and select the `telco-churn` Python 3.12.11 kernel. The notebook expects its working directory to be the repository root or notebook directory. Its environment-name assertion is intentional.

Restart/Run All only when deliberately repeating EDA; it writes the five existing EDA figures. No imputer, encoder, scaler or classifier is fitted there. `nbformat`/`nbconvert` are not installed in the pinned environment, so no headless notebook execution command is claimed here.

The documentation phase redacted one saved interpreter-output line without changing source or rerunning cells. Because the source still prints `sys.executable`, a future run can reintroduce a local path. Review saved outputs before publication. Redacting the working copy does not remove historical Git copies.

Earlier preservation inventories describe files at their experiment timestamps, so their historical notebook hash remains unchanged. The approved privacy-only before/after hashes are documented in the checklist; older experiment records were not rewritten.

## A. Inference with the existing verified artifact

Required: complete runtime source, pinned environment, [model_pipeline.joblib](../artifacts/model_pipeline.joblib) and [model_metadata.json](../artifacts/model_metadata.json). Not required: customer dataset, notebook, training scripts being executed, or saved validation/test predictions.

```bash
python -m src.verify_artifact
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

The verifier checks compatibility, runtime-source fingerprints, artifact SHA-256/size and fitted pipeline structure. It performs synthetic inference without fitting. The service verifies and loads once per lifespan. Startup failure leaves it unready; invalid requests return 422, unavailable-model requests return 503 and inference failures return controlled 500 responses.

Open `http://127.0.0.1:8000/docs`. Schema: `http://127.0.0.1:8000/openapi.json`. Stop the terminal server with Ctrl+C. There is no authentication: retain loopback-only networking.

The metadata threshold `0.3740078870345785` is authoritative; production uses `score >= threshold` and never the classifier's ordinary `predict()`. Scores are uncalibrated. Only load trusted joblib files: a matching checksum does not establish authenticity.

## B. Repeat training and threshold experiments separately

The previously executed default entry points were:

```bash
python -m src.train
python -m src.threshold_analysis
```

**Do not execute these defaults in the accepted workspace.** Both write their default result files without overwrite guards. They have no output-directory command-line flags; even `--help` is not an advertised interface. Use their existing Python parameters in a new directory instead:

```bash
python - <<'PY'
from pathlib import Path
from src.train import run_experiments
from src.threshold_analysis import run_threshold_analysis

destination = Path("results/reproduction_01")
destination.mkdir(exist_ok=False)
run_experiments(output_dir=destination)
run_threshold_analysis(results_dir=destination, output_dir=destination)
PY
```

This source-inspected recipe fits the five original configurations on training only and selects thresholds using validation only. It does not prepare/score real test predictors, create production model artifacts, tune hyperparameters or replace the locked production decision.

The results include new timestamps and measured runtimes. They are new experimental records, even if predictive results reproduce. Do not expect byte-identical JSON metadata or benchmark/training times. Any numerical discrepancy or changed recommendation must be reported rather than used to silently revise the approved production configuration.

## C. Reconstruct the accepted historical model

The original `python -m src.final_evaluation` command was executed once and accepted. Its default destinations now exist, so it refuses to start fitting/evaluation again.

More importantly, [the final-evaluation driver](../src/final_evaluation.py) pins the SHA-256 of the approved historical [selection record](../results/selected_configuration.json), which also pins training metadata and validation predictions. A freshly written record from B has a different timestamp and hashes. It **cannot automatically feed this historical driver**. Do not alter the approval constant, edit metadata to disguise a new run, relax tolerances or change the threshold.

To deliberately repeat the historical reconstruction, copy the approved inputs into a fresh destination:

```bash
python - <<'PY'
from pathlib import Path
import shutil
from src.final_evaluation import run_final_evaluation

destination = Path("results/historical_reproduction_01")
destination.mkdir(exist_ok=False)
names = [
    "selected_configuration.json",
    "training_run.json",
    "validation_predictions.csv",
    "validation_comparison.csv",
    "class_weight_comparison.csv",
    "threshold_search.csv",
    "threshold_comparison.csv",
    "cost_sensitivity.csv",
]
for name in names:
    shutil.copyfile(Path("results") / name, destination / name)

run_final_evaluation(
    results_dir=destination,
    artifact_dir=destination / "artifacts",
)
PY
```

This recipe has been inspected, **not executed in the documentation phase**. It requires the accepted dataset, sources, versions and original records. It fits only the selected pipeline on original training, checks validation labels/membership, and requires probability agreement with `rtol=0, atol=1e-12` plus identical decisions at the exact threshold. Test preparation is forbidden until this gate passes. It then performs the two predefined test operating points and serializes the exact evaluated pipeline into the separate destination.

This is an intentional new execution of historical test evaluation, not a routine inference prerequisite. It was not run for documentation, and its outputs must not replace the accepted production artifacts. Different numeric libraries/hardware can affect tight reproduction; a failed gate must stop the run, not trigger tolerance changes.

To verify that separate artifact afterward, supported verifier options are:

```bash
python -m src.verify_artifact \
  --artifact results/historical_reproduction_01/artifacts/model_pipeline.joblib \
  --metadata results/historical_reproduction_01/artifacts/model_metadata.json
```

Historical metadata uses logical evaluation references such as `results/final_test_metrics.json`; when inspecting a separate reproduction, resolve the corresponding files in that run's destination rather than confusing them with accepted default outputs.

## Output protection and entry points

| Component | Accepted entry point / supported alternatives | Existing-output behaviour |
|---|---|---|
| Ingestion | `python data/fetch_data.py` | Overwrites its local dataset destination. |
| Training | `python -m src.train`; function `run_experiments(data_path=None, output_dir=None)` | Can overwrite result files. |
| Threshold analysis | `python -m src.threshold_analysis`; function `run_threshold_analysis(results_dir=None, data_path=None, output_dir=None)` | Can overwrite result files. |
| Final evaluation | `python -m src.final_evaluation`; function `run_final_evaluation(data_path=None, results_dir=None, artifact_dir=None)` | Rejects existing final outputs/artifacts before fitting. |
| Artifact verification | `python -m src.verify_artifact`; `--artifact`, `--metadata` | Read-only verification/inference; no retraining. |
| Benchmark | `python -m serving.benchmark`; `--output-dir` | Rejects existing benchmark outputs before launching a server. |
| Monitoring | `python -m monitoring.drift_check`; `--output-dir` | Rejects existing monitoring outputs. |

[src/evaluate.py](../src/evaluate.py) is a shared library used by the workflow, not a separate evaluation CLI. Changing output directories does not change fixed benchmark concurrency/port settings or select another production model for monitoring.

## Benchmark and monitoring reproduction

These default commands produced the accepted experiments previously:

```bash
python -m serving.benchmark
python -m monitoring.drift_check
```

Their default outputs now exist, so repeats require fresh destinations:

```bash
python -m serving.benchmark --output-dir results/benchmark_repeat_01
python -m monitoring.drift_check --output-dir results/monitoring_repeat_01
```

The alternative CLI destinations are supported in source but were not exercised during documentation. Do not rerun these commands merely to populate a report: use the accepted [benchmark](../results/benchmark_summary.csv) and [monitoring](../results/monitoring_report.json) outputs.

The benchmark owns one Uvicorn process at `127.0.0.1:8000`, with one worker, no reload and disabled access logging. Stop a manual service first. It rejects an occupied port, never reuses/kills an unrelated server, keeps application logging, and cleans up its owned process. Exactly 50 warm-ups and 1,000 measured requests run at each concurrency 1/5/10. Synthetic payloads contain no real customer records/IDs; invalid HTTP 200 bodies are failures. The full client request-response duration differs from internal logging timings. Loopback and synthetic-workload limitations apply.

Monitoring reloads only the original training population for references/scenarios and uses the unchanged accepted artifact. Exact KS observations are memory-only; later exact KS comparisons require reloading the fingerprint-verified training population. It reads saved benchmark aggregates rather than performing new load tests. Independent scenarios and hypothetical degraded-system examples are not consecutive production windows or actual incidents. No scheduler, automatic retraining or deployment is implemented.

## Consolidated regression testing

```bash
conda run -n telco-churn python -m pytest tests -v
```

The approved consolidated documentation-phase execution already completed: **339 collected, 339 passed, 0 failed, 0 skipped, 1 retained warning, 92.27 seconds**. The module breakdown is in the checklist. It was not rerun for the clean archive checkout or this status correction.

The suite requires the local dataset, saved EDA notebook, accepted experiment records and production artifact pair. Dataset integration tests deliberately fail if the CSV is missing. Two real-data preprocessing cases fit new preprocessors on training and transform validation/test predictors to check dimensions and unchanged learned statistics; they do not evaluate production classifier performance. Other model fits and serialization use synthetic data and temporary directories. API integration reads the accepted artifact without fitting, and benchmark mechanics use test doubles rather than a new load test.

The accepted non-blocking Starlette TestClient deprecation warning remains visible; no dependency upgrade or test change is warranted just to suppress it. If a test fails, report its cause and seek approval before changing frozen technical code. Compare protected-file hashes before/after; ignore ordinary cache generation and report unrelated OS metadata separately.

## Manual demonstration and genuine screenshots

1. Start the service using workflow A, then open `http://127.0.0.1:8000/docs`.
2. Capture both endpoint names and the expanded `/health` response: HTTP 200, ready, model `logistic_balanced`, version `1.0.0`.
3. In `/predict`, use the complete `demo-001` JSON from the [README example](../README.md#api-contract-and-demonstration). Capture the submitted synthetic request and actual HTTP 200 response. The accepted score was also reproduced by the independent archive checkout; any newly observed last-bit difference should not be edited away.
4. Optionally submit `{"tenure":12}` to capture HTTP 422. To demonstrate malformed numeric input instead, keep the complete record but set `MonthlyCharges` to `"invalid"`.
5. Keep screenshots genuine and readable; crop irrelevant browser/terminal personal details without altering response content. Three screenshots are sufficient: Swagger/health, successful prediction, and optional validation failure.
6. Stop the server with Ctrl+C. These are manual smoke demonstrations, not formal latency measurements.

Actual API screenshots remain pending. The separately approved clean archive checkout produced the accepted HTTP verification above, but no screenshots; no new HTTP requests were made during this documentation-only status correction. Exact submission filename confirmation, the final academic PDF and final rubric review also remain pending.

## Data, licensing and history

The raw CSV stays ignored. [Validation predictions](../results/validation_predictions.csv) contain sample identifiers, true labels and scores for five configurations; [test predictions](../results/test_predictions.csv) contain identifiers, labels, scores and both predefined classifications. Their publication is a deliberate disclosure of sample-level outputs, not aggregate anonymization.

Attribute [IBM's dataset source](https://github.com/IBM/watsonx-ai-samples/tree/master/cpd4.5/data/customer_churn) and its [upstream repository licence](https://github.com/IBM/watsonx-ai-samples/blob/master/LICENSE). No dataset-specific licence or institutional redistribution clearance is invented here. No licence for this project's original code has been added. The outputs are already public, but dataset redistribution and institutional review remain pending; publication does not establish clearance.

The notebook redaction changes the current saved file only. It does not erase previously published copies or rewrite Git history.
