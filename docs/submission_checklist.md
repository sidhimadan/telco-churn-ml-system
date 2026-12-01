# Submission checklist and publication procedure

This is a preparation checklist, not a claim that publication or academic submission is complete. The technical implementation and accepted experimental outputs are frozen. No final PDF or new screenshot has been created during documentation.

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

The read-only audit confirmed that [the repository](https://github.com/sidhimadan/telco-churn-ml-system) is public. Its 52 published files matched local Git blob hashes, but these **ten existing local files were missing from public main**:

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

The missing evaluation module would break serving imports in a clean clone. These files must be published as existing accepted deliverables, not regenerated. This is the audit's recorded state, not a claim that the discrepancy can never change.

A post-documentation read-only public-tree check confirmed that all ten accepted files were still missing; the two new documentation files were absent and the public README was not the updated local version. Publication, including the notebook privacy correction, remains pending. No Git mutation was performed.

- [ ] Publish the ten missing files plus the approved documentation and redacted notebook, after explicit publication approval.
- [ ] Recheck public `main`, repository visibility and exact file contents after publication.
- [ ] Verify clean-clone environment setup and existing-artifact inference without training/customer datasets.
- [ ] Confirm that raw data, IDE settings, OS metadata, caches and logs remain excluded. The current ignore rules already cover them.
- [ ] Review sample-level prediction CSV redistribution and institutional academic-submission requirements; independent clearance has not been established.
- [ ] Decide separately whether to add a licence for original code. No licence is added automatically.

Git is unavailable in the agent execution environment because macOS developer tools are missing. Nothing was installed, committed, pushed or history-rewritten. The commands below are for later **manual execution with a working Git installation**, not actions already performed.

## Exact manual publication procedure

Do this only after review and explicit approval. Run from the repository root. Confirm that the current branch is `main`, origin is the intended repository, and there are no unrelated staged changes. If those conditions fail, stop; do not silently switch branches, reset, rebase or include someone else's changes.

```bash
git status --short
git branch --show-current
git remote -v
git diff --cached --name-only
git ls-remote origin refs/heads/main
git log -1 --oneline
```

If remote changes need reconciliation, review them first. Do not force-push. Stage exactly the approved four edited/new deliverables and ten missing files, rather than using `git add .`:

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

Review the staged set and confirm that no production artifact, metadata, accepted technical code content, test logic, requirements, dataset or older experiment result was changed. The ten missing files are additions of their accepted bytes, not new experiments. Ignore rules are unchanged. Do not commit if unrelated staged files are present.

Only after that review:

```bash
git commit -m "Document reproducibility and complete submission files"
git push origin main
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Compare the local and remote commit IDs, then inspect the public files. Removing the notebook's current saved path does not remove it from earlier public commits; no history rewrite is proposed.

## Manual demonstration and academic submission

- [ ] Capture actual Swagger UI with both endpoints and successful health response.
- [ ] Capture an actual complete `demo-001` request and successful prediction response.
- [ ] Optionally capture the controlled HTTP 422 response for an invalid request.
- [ ] Use genuine screenshots, not fabricated examples; avoid private local paths or unrelated personal details in screenshots.
- [ ] Prepare one consolidated technical PDF; do not submit the README in place of the report.
- [ ] Use the recommended **6–10-page** length, with balanced coverage of all five rubric criteria.
- [ ] Include a clickable public repository link on the **title page and in Section 6**.
- [ ] Confirm and use the exact assignment/LMS-required PDF filename. **Not yet verified; no filename is invented here.**
- [ ] Check PDF readability, figure labels, clickable links and consistency with full-precision structured results.
- [ ] Describe costs as hypothetical misclassification costs, scores as uncalibrated, benchmark conditions as local/synthetic, and drift examples as simulations.
- [ ] Preserve the historical approval-gate limitation and distinguish source-inspected rerun recipes from executed results.
- [ ] Complete final institutional/redistribution checks and submit through the required portal.

The supplied PDF did not establish an exact submission filename during this documentation pass; obtain that instruction from the authoritative assignment brief/LMS. No final academic PDF is created at this checkpoint.
