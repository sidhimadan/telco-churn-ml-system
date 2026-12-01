# Telco Churn: Mini Production ML System

An MSc Data Science and AI project for BITS Pilani's **Machine Learning Model Engineering** assignment, “Design and Build a Mini Production ML System.” The objective is a reproducible customer-churn classifier with a validated REST interface, empirical HTTP measurements and an offline monitoring demonstration—not maximum accuracy or an enterprise deployment.

Repository: [sidhimadan/telco-churn-ml-system](https://github.com/sidhimadan/telco-churn-ml-system).

See the [reproducibility guide](docs/reproducibility.md) for verification evidence and safe rerun instructions, and the [submission checklist](docs/submission_checklist.md) for remaining academic-submission tasks. The technical implementation is permanently frozen for this assignment.

Verified technical implementation commit: **26608684f4b5f6cbbd08a0eaa6a208e0515e6bfe**. Unauthenticated public repository verification found **64/64 matching files, zero missing files and zero content discrepancies**. All **57 relative documentation links** were verified, and GitHub rendered the Mermaid architecture successfully. These checks describe that published commit, before this documentation-only status correction.

## Problem and dataset

The business use case is to flag customers for possible retention review. The original IBM Telco Customer Churn dataset contains **7,043 records and 21 columns**. `Churn` is encoded as Yes = 1 and No = 0; `customerID` is retained for traceability but excluded from predictors. The model uses three numerical and 16 categorical predictors, including categorical `SeniorCitizen`.

For a customer feature vector $x$, the pipeline returns a class-1 score $s(x)$. The production decision is:

$$
\hat y = \mathbf{1}[s(x) \ge t],\qquad t=0.3740078870345785.
$$

The class-weighted score is **not calibrated**: a score of 0.70 is not verified to mean a 70% real-world churn probability.

Source: [IBM's original 21-column CSV](https://github.com/IBM/watsonx-ai-samples/blob/master/cpd4.5/data/customer_churn/WA_FnUseC_TelcoCustomerChurn.csv), downloaded by [data/fetch_data.py](data/fetch_data.py). The upstream repository publishes an [Apache-2.0 licence](https://github.com/IBM/watsonx-ai-samples/blob/master/LICENSE); no separate dataset-specific notice was identified in that directory. This is attribution, not a claim of independently cleared redistribution rights or a licence for this project's original code.

The raw CSV is excluded from Git. Saved validation/test prediction CSVs contain **IBM sample customer identifiers, true labels and prediction outputs**; they are not anonymized aggregate reports. These outputs are published, but dataset redistribution and institutional review remain unresolved; publication does not establish clearance.

Data-quality checks found no duplicate records/IDs or explicit nulls, but 11 blank `TotalCharges` values, all at zero tenure. Deterministic cleaning converts charges to numbers and fills those conditional blanks with zero, assuming no accrued charges. Other missing numbers use training-fitted median imputation; categorical values use training-fitted mode imputation and unknown-safe one-hot encoding. Valid outliers are retained.

The shuffled stratified split is **4,930 training / 1,056 validation / 1,057 test**, using two `train_test_split` calls: 70:30, then the temporary 30% into equal validation/test halves, both with `random_state=42`. All records are covered with no customer overlap. The dataset has no timestamps, so this is not a verified future-period evaluation.

## Architecture

```mermaid
flowchart TB
  subgraph Offline["Offline development and evaluation"]
    D["Dataset ingestion and validation"] --> S["Stratified 70:15:15 split"]
    S --> T["Training: 4,930"]
    S --> V["Validation: 1,056"]
    S --> H["Held-out test: 1,057"]
    T --> F["Five complete pipelines<br/>training-only preprocessing and fitting"]
    F --> C["Validation model comparison"]
    V --> C
    C --> L["Validation-only cost and threshold selection<br/>lock production configuration"]
    T --> R["Selected-model reconstruction<br/>validation reproduction gate"]
    L --> R
    V --> R
    R -->|"Gate passes"| E["Fixed held-out test evaluation"]
    H --> E
    E --> A["Exact evaluated pipeline artifact<br/>and metadata"]
  end
  subgraph Online["Online inference: no fitting"]
    A --> B["Verify at startup; load once"]
    Q["HTTP client"] --> P["Pydantic request validation"]
    P --> I["Fitted cleaning, preprocessing<br/>and class-1 scoring"]
    B --> I
    I --> K["Metadata-driven threshold decision"]
    K --> O["JSON response"]
    O --> Q
    X["Synthetic benchmark client<br/>times full HTTP lifecycle"] -->|"HTTP POST /predict"| P
    O -->|"HTTP status and response body"| X
  end
  subgraph Monitoring["Offline monitoring demonstration: not continuous"]
    T --> M["Training-only aggregate reference"]
    A --> M
    M --> N["Input quality, feature and prediction drift"]
    X -. "Saved benchmark summaries" .-> Z["System-health rule evaluation"]
    N -->|"Candidate alerts"| U["Investigate alerts; manual review<br/>or suspend automated retention decisions"]
    Z --> U
  end
```

No automatic retraining, threshold adjustment, rollback, cloud deployment or continuous telemetry is implemented.

## Repository layout

```text
data/fetch_data.py                    Dataset ingestion; downloaded CSV is ignored
notebooks/01_exploratory_analysis.ipynb Executed EDA and leakage audit
src/data_pipeline.py                 Validation, cleaning, splits and preprocessing
src/train.py                         Five training/validation configurations
src/evaluate.py                      Shared metrics and class-1 score extraction
src/threshold_analysis.py            Validation-only thresholds and assumed costs
src/final_evaluation.py              Historical reconstruction, gate and test evaluation
src/verify_artifact.py               Trusted artifact loading and independent verification
artifacts/model_pipeline.joblib      Verified fitted production pipeline
artifacts/model_metadata.json        Authoritative inference threshold and provenance
serving/app.py, schemas.py, inference.py  Single-record FastAPI service
serving/benchmark.py                 Managed local HTTP benchmark
monitoring/drift_check.py            Offline monitoring demonstration
tests/                              Seven focused test modules
results/                            Full-precision experiment records and predictions
results/figures/                     Report-quality figures
docs/                               Reproduction and submission guidance
requirements.txt                    Pinned environment dependencies
```

## Environment and inference quick start

The tested environment is **macOS, Conda `telco-churn`, Python 3.12.11**. All 70 requirement pins matched the existing environment at the documentation audit; a new installation or other operating system has not been certified.

For a new environment, from the repository root:

```bash
conda create -n telco-churn python=3.12.11
conda activate telco-churn
python -m pip install -r requirements.txt
python -m pip check
```

Skip creation/installation when using the existing configured environment. Inference requires the complete repository source and artifact pair, but **not the dataset, EDA notebook or training execution**:

```bash
python -m src.verify_artifact
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Open [Swagger UI](http://127.0.0.1:8000/docs), or call `GET /health` and `POST /predict`. Use one worker, no reload, and loopback networking for the documented local setup. Stop with Ctrl+C.

Independent clean archive checkout inference verification **passed** at the verified commit. Git was unavailable in the Codex execution environment, so the official GitHub archive—not a Git clone—was used. All 64 downloaded files matched public Git blob hashes. Python 3.12.11 and all 70 pins matched in the reused compatible Conda environment, project imports resolved inside the temporary checkout, and the raw dataset was absent. Artifact verification succeeded for four synthetic records without fitting or notebook execution.

The isolated service returned HTTP 200 for health, prediction, Swagger and OpenAPI; an incomplete request returned 422. The documented `demo-001` score reproduced exactly as **0.4602501781327919**, with absolute difference **0.0** and matching classification, threshold and model version. The temporary server and checkout were cleaned up, and all 67 original non-cache files remained unchanged during that verification. See the [detailed verification record](docs/reproducibility.md#accepted-publication-and-clean-archive-verification). This verifies checkout portability with an existing compatible environment; **fresh-environment installation remains unverified**.

## Experimental workflow and model choice

To obtain data in a clean checkout, run `python data/fetch_data.py` **only when the dataset is absent**. Its expected local SHA-256 is:

```text
a0ea74c48c1063be89a73ce3fb868593604c0129f2bf581934f04983d728b3b5
```

The workflow is ingestion → optional EDA → training/validation comparison → validation-only threshold selection → selected-model reconstruction and validation gate → fixed test evaluation and serialization. Do not blindly rerun every module in the accepted workspace: training and threshold analysis overwrite default results, while later stages refuse existing outputs.

The [reproducibility guide](docs/reproducibility.md) distinguishes existing-artifact inference, isolated experimental reruns and reconstruction using accepted historical records. Freshly regenerated records cannot automatically enter the historical final-evaluation driver because it pins the approved selection record's byte-level hash.

Five independent pipelines were fitted on training only. Logistic Regression uses scaled numerical features; Random Forest and Dummy do not. Weighted/unweighted pairs differ only in `class_weight`. Logistic Regression uses `lbfgs`, `C=1`, `l1_ratio=0`, `max_iter=2000`, `tol=1e-4`; forests use 300 trees, `min_samples_leaf=5`, `max_features="sqrt"`, `n_jobs=1`. Random state is 42 where applicable.

Validation results at the initial threshold **0.5**:

| Configuration | AP | ROC-AUC | Precision | Recall | Macro F1 | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy prior | 0.265152 | 0.500000 | 0.000000 | 0.000000 | 0.423581 | 0.734848 | 0.194846 |
| Logistic, unweighted | 0.630769 | 0.845368 | 0.645914 | 0.592857 | 0.744045 | 0.805871 | 0.136667 |
| Logistic, balanced | 0.631446 | 0.844866 | 0.506667 | 0.814286 | 0.713197 | 0.740530 | 0.171648 |
| Forest, unweighted | 0.621996 | 0.840931 | 0.635556 | 0.510714 | 0.715029 | 0.792614 | 0.138008 |
| Forest, balanced | 0.621837 | 0.840733 | 0.530516 | 0.807143 | 0.729786 | 0.759470 | 0.162296 |

AP means Scikit-learn **Average Precision**, not trapezoidal PR-AUC. Brier is mean squared probability error; lower is better, but it is not a calibration test alone. Balanced training weights are `N / (2 × class count)`: approximately 0.680563 for retained and 1.884557 for churned customers.

Production selection excluded Dummy, retained learned configurations within an absolute **0.01 AP tolerance**, then minimized the predefined estimated validation cost. That tolerance is an engineering convention, not statistical significance. The selected **balanced Logistic Regression** at **0.3740078870345785** had estimated cost INR 42,900 versus INR 43,100 for threshold-adjusted unweighted Logistic Regression. The INR 200 difference does not establish statistical superiority.

See [model comparison](results/validation_comparison.csv), [threshold comparisons](results/threshold_comparison.csv), [cost sensitivity](results/cost_sensitivity.csv) and the unchanged [historical selection record](results/selected_configuration.json). Its pending-approval status reflects when it was written; subsequent approval is recorded in production metadata.

## Final evaluation and verified artifact

The selected pipeline was refitted on the original training partition only. Before test preparation, its validation scores reproduced the saved scores with **maximum and mean absolute difference 0**, **0 changed decisions**, and `rtol=0, atol=1e-12`. No training-plus-validation refit was performed.

| Metric | Validation, locked threshold | Test, locked threshold | Test, reference threshold 0.5 |
|---|---:|---:|---:|
| AP | 0.631446 | 0.659157 | 0.659157 |
| ROC-AUC | 0.844866 | 0.844838 | 0.844838 |
| Brier | 0.171648 | 0.162850 | 0.162850 |
| Precision | 0.456172 | 0.455556 | 0.517730 |
| Recall | 0.910714 | 0.875445 | 0.779359 |
| Macro F1 | 0.674711 | 0.672411 | 0.716753 |
| Accuracy | 0.688447 | 0.688742 | 0.748344 |
| Flagged customers | 559 / 1,056 | 540 / 1,057 | 423 / 1,057 |
| Hypothetical estimated cost, INR | 42,900 | 46,900 | 51,400 |

Test confusion matrices `[[TN, FP], [FN, TP]]` are **[[482, 294], [35, 246]]** at the locked threshold and **[[572, 204], [62, 219]]** at 0.5. Threshold changes do not change AP, ROC-AUC or Brier because they use the same probability scores.

The simplified cost is `100 × FP + 500 × FN`, with zero incremental TP/TN cost. These are **illustrative assumptions, not IBM financial data, measured retention savings or verified ROI**. Test estimated cost decreased by INR 4,500 (8.75%), with 27 fewer missed churners, 90 additional unnecessary alerts and 117 additional flagged customers. This does not prove interventions work. The threshold remained fixed irrespective of test results.

The [production pipeline](artifacts/model_pipeline.joblib) is **2,701 bytes**, version **1.0.0**, accepting 19 raw fields and producing 46 transformed features internally. It includes the cleaner, numerical imputer/scaler, categorical imputer/encoder and fitted classifier. The exact evaluated object was serialized and verified in a fresh process without datasets or retraining.

```text
Artifact SHA-256:
adc9d0bc716f9a23fdb60e8d42b86c5c875647ee17646cb7fc8f9e02fc321275
```

[Metadata](artifacts/model_metadata.json) owns the full-precision threshold. Production classification uses `score >= threshold`, never the classifier's ordinary `predict()`. SHA-256 checks integrity, **not authenticity**: load joblib files only from trusted sources. Exact environment versions and runtime source hashes are checked before trusted loading.

Evidence: [validation reproduction](results/validation_reproduction.json), [final test metrics](results/final_test_metrics.json), [artifact verification](results/artifact_verification.json) and [test figures](results/figures/test_confusion_matrices.png).

## API contract and demonstration

`GET /health` returns readiness and model information. `POST /predict` accepts one JSON object with all 19 predictor keys; explicit nulls are allowed, absent fields are not. Optional `customerID` is traceability only and never enters preprocessing. Extra fields and batch requests are rejected.

Numeric strings follow shared validation. Booleans, malformed/nonfinite numbers, negative values and fractional tenure are rejected; historical maximum values are not hard limits. Empty categorical strings mean missing, and unseen categorical strings are accepted. An all-null record is technically valid but has little customer-specific information and may be unreliable.

Previously used complete synthetic request:

```bash
curl -i http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "customerID": "demo-001",
    "tenure": 12,
    "MonthlyCharges": 65.0,
    "TotalCharges": "780.0",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
  }'
```

Previously observed **live HTTP 200** response for `demo-001`, also reproduced exactly during the independent clean archive checkout verification (no API rerun during this status correction):

```json
{
  "customerID": "demo-001",
  "churn_probability_score": 0.4602501781327919,
  "churn_prediction": 1,
  "churn_label": "Yes",
  "decision_threshold": 0.3740078870345785,
  "model_version": "1.0.0",
  "probability_calibrated": false
}
```

Health: `curl -i http://127.0.0.1:8000/health`. An intentionally incomplete request returns **422**:

```bash
curl -i http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"tenure":12}'
```

Startup verification failure leaves the app unready: health and valid prediction requests return **503**. Unexpected inference failures or invalid model outputs return controlled **500** errors. Responses and operational logs omit payloads, identifiers, raw exceptions and local paths; no substitute predictions are fabricated. Request and internal inference timings are distinct from client HTTP latency.

## HTTP performance benchmark

One loopback Uvicorn process, one worker, no reload, application logging enabled and access logging disabled. Each scenario had 50 successful warm-ups excluded from 1,000 measured requests. Fresh persistent connection pools were reused within each scenario. The identical synthetic mix was 900 ordinary, 50 supported missing-value and 50 unseen-category requests, with bounded concurrency and no retries.

| Concurrency | p50 ms | p95 ms | p99 ms | Successful predictions/s | Failed / measured |
|---:|---:|---:|---:|---:|---:|
| 1 | 51.400 | 56.350 | 77.990 | 18.829 | 0 / 1,000 |
| 5 | 245.665 | 288.810 | 398.124 | 19.827 | 0 / 1,000 |
| 10 | 508.129 | 651.580 | 1,002.484 | 19.086 | 0 / 1,000 |

Observed startup readiness was **4.421566 seconds**, with 0.1-second polling. All 3,000 measured and 150 warm-up requests succeeded with valid response bodies and no timeouts. Successful-response latency includes client request execution through complete response retrieval; percentiles use linear interpolation. The 10-second request deadline is not an SLA.

Concurrency 5 improved throughput by only 5.30% while substantially increasing tail latency; concurrency 10 offered little improvement over sequential execution. These are single-run, closed-loop synthetic measurements on shared client/server hardware, not maximum sustainable capacity or evidence of a telecom production SLA.

For an intentional repeat, first stop any manually started server; the benchmark owns and cleans up its server and rejects an occupied port:

```bash
python -m serving.benchmark --output-dir results/benchmark_repeat_01
```

Use a fresh directory. See [summary](results/benchmark_summary.csv), [individual outcomes](results/benchmark_requests.csv), [environment and methodology](results/benchmark_metadata.json) and [latency figure](results/figures/benchmark_latency.png).

## Offline monitoring and reliability

The reference uses only the original 4,930 training records. It saves aggregates, not raw rows, identifiers or individual scores. Reference mean/median scores are 0.413994 / 0.389520; 2,544 customers (51.6024%) are flagged. Numerical monitoring uses fixed reference quantile bins, PSI and descriptive KS without p-values. All 16 categorical features include missing and unseen buckets. PSI uses epsilon `1e-6` with renormalization: <0.10 stable, ≥0.10 warning, ≥0.25 critical.

| Scenario, 1,000 records each | Controlled construction | Overall candidate severity |
|---|---|---|
| A | Training sample without replacement, seed 42 | Stable |
| B | A with both billing fields multiplied by 1.25 | Critical |
| C | Whole-row resampling: 700 month-to-month / 300 other contracts, seed 43 | Warning |
| D | 400 disjoint modified rows, seed 44: 100 missing each in two billing fields and TechSupport; 50 unseen each in PaymentMethod and Contract | Critical |

C raised the flagged rate to 61.5%, a 9.90-percentage-point change. D had severe input-quality changes despite stable prediction-distribution indicators. A six-row synthetic validation demo rejected four invalid records and scored only two. These are simulations, **not actual temporal or concept drift**; no performance was calculated using labels from modified rows.

An intentional repeat uses a fresh output directory:

```bash
python -m monitoring.drift_check --output-dir results/monitoring_repeat_01
```

The [monitoring report](results/monitoring_report.json) documents input-quality rules, provisional concurrency-5 health targets, minimum sample counts and persistence. Ordinary alerts require two consecutive eligible windows; readiness/integrity failures are immediate. Independent scenarios do not establish persistence. Warning/critical responses involve investigation, manual review or suspension of automated retention decisions—not automatic threshold changes or retraining. Rollback requires a previously validated compatible artifact, if available.

Future concept-drift assessment requires a business-agreed outcome/horizon, matured labels and a comparable prospective baseline. Monthly cohorts need at least 1,000 labels and 100 examples of each class. Track label delay/coverage, prevalence, intervention effects, AP, ROC-AUC, precision, recall and assumed cost/customer. Historical validation/test results are descriptive context, not an automatically valid temporal baseline.

## Tests and limitations

```bash
conda run -n telco-churn python -m pytest tests -v
```

The documentation-phase consolidated run collected **339 tests: 339 passed, 0 failed, 0 skipped**, in **92.27 seconds**, with one retained Starlette TestClient deprecation warning. The full suite requires the downloaded CSV, saved notebook, production artifact pair and accepted experiment records. It includes real-data preprocessing integration checks and synthetic classifier fits/temporary serialization, but does not refit the production model or rerun its final test evaluation. Missing dataset integration inputs fail rather than skip. Dependencies were not upgraded to hide the warning. The module breakdown is recorded in the [submission checklist](docs/submission_checklist.md).

Limitations include cross-sectional data and unverified prediction-time availability, one fixed split, no temporal validation or calibration, illustrative costs, synthetic monitoring/benchmark workloads and no demonstrated retention effectiveness. The API is a local single-record service with no authentication, database or cloud infrastructure. Fresh-environment installation remains unverified. Actual API screenshots, dataset redistribution and institutional review, exact submission filename confirmation, the final academic PDF and final rubric review remain pending.
