# Submission checklist and publication procedure

Public repository verification and independent clean archive checkout inference have passed. Academic submission is not yet complete. The technical implementation and accepted experimental outputs are permanently frozen for this assignment; this update corrects documentation status only. No final PDF or actual API screenshot has been created.

## Local deliverables

- [x] Complete local [source](../src/), [serving](../serving/), [monitoring](../monitoring/) and seven [test modules](../tests/).
- [x] Verified production [pipeline](../artifacts/model_pipeline.joblib) and [metadata](../artifacts/model_metadata.json): version 1.0.0, threshold 0.3740078870345785, artifact size 2,701 bytes.
- [x] Existing [requirements](../requirements.txt): Python 3.12.11; all 70 installed pins matched at audit. macOS is the tested platform.
- [x] [Dataset ingestion](../data/fetch_data.py), local fingerprint and partition procedure documented; raw CSV remains ignored.
- [x] Accepted [experimental results](../results/) and [figures](../results/figures/) present locally.
- [x] [README](../README.md), [reproduction guide](reproducibility.md) and this checklist written.
- [x] Notebook privacy correction limited to the saved interpreter-path line; no source, analytical result, execution count or embedded figure changed.
- [ ] Recheck notebook saved outputs after any future execution: its unchanged source can print the local interpreter path again.
- [x] Consolidated regression run completed once and actual results recorded below.
- [x] Final before/after protected-file verification completed and recorded below.

### Consolidated regression record

Executed once in the existing `telco-churn` environment:

```bash
conda run -n telco-churn python -m pytest tests -v
```

**Actual result: 339 collected, 339 passed, 0 failed, 0 skipped, 1 warning; Pytest elapsed time 92.27 seconds (1 minute 32 seconds).** The total comes from this execution, not historical cache counts or an assumed sum of previous phases.

| Test module | Collected | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| `test_api.py` | 52 | 52 | 0 | 0 |
| `test_benchmark.py` | 32 | 32 | 0 | 0 |
| `test_final_evaluation.py` | 25 | 25 | 0 | 0 |
| `test_monitoring.py` | 37 | 37 | 0 | 0 |
| `test_pipeline.py` | 129 | 129 | 0 | 0 |
| `test_threshold_analysis.py` | 33 | 33 | 0 | 0 |
| `test_training.py` | 31 | 31 | 0 | 0 |
| **Total** | **339** | **339** | **0** | **0** |

The one `StarletteDeprecationWarning` concerns HTTPX use by Starlette TestClient. It is the existing accepted, non-blocking warning. No HTTPX2 installation, dependency upgrade, test modification or second consolidated run was performed. Synthetic fitting and temporary artifacts inside existing tests were permitted; no production-model fit, model reconstruction on real data, new held-out classifier evaluation, full benchmark or monitoring experiment was performed.

### Preservation record

The before snapshot contained **65 non-cache files**. All **62 protected files excluding the two approved existing-file edits and OS metadata** retained their SHA-256 hashes: technical source, tests, production artifact/metadata, requirements, dataset, selected configuration and every earlier result/figure were unchanged. Existing-file changes were limited to the README and the exact notebook redaction. The only new non-cache files were the reproduction guide and this checklist.

An unrelated macOS `.DS_Store` metadata file changed between snapshots; it was not edited or restored by this work. Ordinary test caches are excluded from the protected-content comparison.

Notebook correction: cell 20 (ID `eda_code_01`), first stdout output, first text element—JSON field `cells[19].outputs[0].text[0]`. It now reads `Execution interpreter: [local path redacted for privacy]` followed by the original newline. The code cell's execution count remains 14. Its source, all other output text, metadata, execution counts and embedded figures are byte-preserved. Whole-file SHA-256 matched the exact expected one-line replacement; JSON parsing passed with 29 cells and no remaining real home-directory path.

```text
Notebook before: 7c1b41729a0bbd8e30afdafb6d4ed835f1c2c7ee520b672d282473c1011158c7
Notebook after:  5083277df3a58c7e5e84d0ff3a012d3dda7cf411c9710376ba17c538e9fe0bd4
Artifact before/after:
adc9d0bc716f9a23fdb60e8d42b86c5c875647ee17646cb7fc8f9e02fc321275
```

Documentation checks resolved 57 local Markdown links, parsed the JSON example and syntax-checked three alternative Python snippets without executing them. No technical workflow was rerun for these checks.

VS Code also reports an existing unused `np` import in the notebook. Its source was deliberately preserved; this editor hint is not an additional Pytest warning or a notebook JSON error.

## Public main discrepancies

**Resolved historical finding.** The earlier read-only audit found 52 matching published files, with the following ten local files missing at that time. All ten have since been published and verified; they are not outstanding deliverables:

1. [src/train.py](../src/train.py)
2. [src/evaluate.py](../src/evaluate.py)
3. [tests/test_training.py](../tests/test_training.py)
4. [results/training_run.json](../results/training_run.json)
5. [results/validation_comparison.csv](../results/validation_comparison.csv)
6. [results/class_weight_comparison.csv](../results/class_weight_comparison.csv)
7. [results/validation_predictions.csv](../results/validation_predictions.csv)
8. [results/figures/validation_precision_recall_curves.png](../results/figures/validation_precision_recall_curves.png)
9. [results/figures/validation_roc_curves.png](../results/figures/validation_roc_curves.png)
10. [results/figures/validation_confusion_matrices.png](../results/figures/validation_confusion_matrices.png)

The then-missing evaluation module would have broken serving imports in a clean checkout. The accepted files were published without regeneration, together with the updated README, two documentation files and sanitized notebook.

Final unauthenticated verification of [the public repository](https://github.com/sidhimadan/telco-churn-ml-system) at technical implementation commit **26608684f4b5f6cbbd08a0eaa6a208e0515e6bfe** found **64/64 matching files, zero missing files and zero content discrepancies**. All **57 relative documentation links** were verified, and GitHub rendered the Mermaid architecture successfully. The public notebook contained the approved privacy redaction and no detected real home-directory paths. These checks describe that published commit before this documentation-only correction.

- [x] Publish the ten originally missing files plus the approved documentation and redacted notebook; completed manually by the repository owner.
- [x] Recheck public `main`, repository visibility and exact file contents: 64/64 matches at the verified commit.
- [x] Verify independent existing-artifact inference from a clean archive checkout without the downloaded dataset or notebook execution.
- [x] Confirm that raw data, IDE settings, OS metadata, caches and logs remain excluded; ignore rules unchanged.
- [ ] Verify fresh-environment installation separately; reusing the existing compatible environment does not establish this.
- [ ] Review sample-level prediction CSV redistribution and institutional academic-submission requirements; independent clearance has not been established.
- [ ] Decide separately whether to add a licence for original code. No licence is added automatically.

### Accepted independent clean archive checkout

Git was unavailable in the Codex execution environment, so the **official GitHub archive for the exact verified commit** was downloaded into a separate temporary directory. This was not a Git clone, and no original project files were copied. All **64 downloaded files matched public Git blob hashes**.

Python **3.12.11** and all **70 pinned dependencies** matched in the reused compatible Conda environment. Project imports resolved inside the temporary checkout; the raw dataset was absent. `python -m src.verify_artifact` passed with four synthetic records, unchanged fitted parameters and no warnings. Model version 1.0.0, threshold 0.3740078870345785, 19 raw predictors, 46 transformed features and the artifact checksum were preserved.

The owned loopback-only server returned **HTTP 200** for health, the documented `demo-001` prediction, Swagger and OpenAPI. The exact score **0.4602501781327919** reproduced with absolute difference **0.0**; classification, threshold and version matched. An incomplete request returned **HTTP 422**. The server stopped, its listener closed and the temporary checkout was removed. All **67 original non-cache files remained unchanged** during that verification. See the [detailed verification record](reproducibility.md#accepted-publication-and-clean-archive-verification).

This verifies archive-checkout inference with an existing compatible environment, **not fresh-environment installation**. No tests, models, API service, benchmark or monitoring experiment were rerun for this status correction. The three current documentation edits have not been committed or pushed by the agent.

## Historical manual publication procedure — completed

The following procedure is retained as the historical publication recipe for the original 14 deliverables, completed manually by the repository owner. It is not a pending instruction to restage technical files. No Git mutation or history rewrite was performed by the agent. Any later publication of this documentation-only correction requires separate approval.

The original pre-publication checks required the repository root, branch `main`, the intended origin and no unrelated staged changes. The recorded commands were:

```bash
git status --short
git branch --show-current
git remote -v
git diff --cached --name-only
git ls-remote origin refs/heads/main
git log -1 --oneline
```

The historical procedure staged exactly the four documentation/privacy deliverables and ten then-missing files, rather than using `git add .`:

```bash
git add -- \
  README.md \
  docs/reproducibility.md \
  docs/submission_checklist.md \
  notebooks/01_exploratory_analysis.ipynb \
  src/train.py \
  src/evaluate.py \
  tests/test_training.py \
  results/training_run.json \
  results/validation_comparison.csv \
  results/class_weight_comparison.csv \
  results/validation_predictions.csv \
  results/figures/validation_precision_recall_curves.png \
  results/figures/validation_roc_curves.png \
  results/figures/validation_confusion_matrices.png

git diff --cached --stat
git diff --cached --name-only
git diff --cached --check
git diff --cached
```

The staged set was reviewed to exclude unrelated changes, production artifact changes and modifications to accepted technical code, tests, requirements, dataset or prior results. The ten then-missing files were additions of their accepted bytes, not new experiments. Ignore rules were unchanged.

The recorded commit and remote-verification commands were:

```bash
git commit -m "Document reproducibility and complete submission files"
git push origin main
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Local and remote commit IDs were subsequently confirmed equal to the verified commit, and public file verification passed. Removing the notebook's current saved path does not remove it from earlier public commits; no history rewrite is proposed.

## Manual demonstration and academic submission

- [ ] Capture actual Swagger UI with both endpoints and successful health response.
- [ ] Capture an actual complete `demo-001` request and successful prediction response.
- [ ] Optionally capture the controlled HTTP 422 response for an invalid request.
- [ ] Use genuine screenshots, not fabricated examples; avoid private local paths or unrelated personal details in screenshots.
- [ ] Prepare one consolidated technical PDF; do not submit the README in place of the report.
- [ ] Use the recommended **6–10-page** length, with balanced coverage of all five rubric criteria.
- [ ] Complete the final rubric review against all five assignment criteria; technical verification is not a substitute for report review.
- [ ] Include a clickable public repository link on the **title page and in Section 6**.
- [ ] Confirm and use the exact assignment/LMS-required PDF filename. **Not yet verified; no filename is invented here.**
- [ ] Check PDF readability, figure labels, clickable links and consistency with full-precision structured results.
- [ ] Describe costs as hypothetical misclassification costs, scores as uncalibrated, benchmark conditions as local/synthetic, and drift examples as simulations.
- [ ] Preserve the historical approval-gate limitation and distinguish source-inspected rerun recipes from executed results.
- [ ] Complete final institutional/redistribution checks and submit through the required portal.

The supplied PDF did not establish an exact submission filename during this documentation pass; obtain that instruction from the authoritative assignment brief/LMS. No final academic PDF is created at this checkpoint.
