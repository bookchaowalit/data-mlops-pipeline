# mlops

Reference MLOps pipeline (dataset contract → train → evaluate → registry → staging → serve → monitor) พร้อม gold dataset สังเคราะห์และ model release `solo-empire-central-assistant`.

ที่มา: ย้ายจาก `solo-empire` เมื่อ 2026-10-11 พร้อมประวัติ git ของ `infra/mlops`, `infra/scripts/mlops`, `infra/tests/mlops`, `infra/tests/fixtures/mlops` (โครงสร้าง `infra/...` เดิมคงไว้).
สถาปัตยกรรม/ระบบ: `systems/ai-data/central-mlops-devsecops-pipeline.md` ใน solo-empire.
Prometheus/Grafana config ของ MLOps อยู่ใน `homelab` (พร้อม `mlops_observability_test.py`).

## Reviewer walkthrough

Run from the repository root with Python 3.10 or later; nothing to install. Use one shell for all steps,
because later steps read files that earlier ones wrote to `$out`:

```bash
out="$(mktemp -d)"
```

### 1. Dataset

[`dataset.py`](infra/scripts/mlops/dataset.py) reads the
[dataset contract](infra/mlops/dataset-contract.json), checks the rows and writes a normalized
bundle with SHA-256 hashes. The data is a small
[synthetic set](infra/mlops/gold/synthetic-gold-v1), not real user data.

```bash
python3 infra/scripts/mlops/dataset.py --contract infra/mlops/dataset-contract.json --output-dir "$out/dataset"
```

Look at: `$out/dataset/dataset-manifest.json` (row counts, source files, hashes).

### 2. Train

[`train.py`](infra/scripts/mlops/train.py) fits the small Naive Bayes classifier in
[`model.py`](infra/scripts/mlops/model.py), then writes the model, its predictions on the
evaluation rows and a candidate release manifest.

```bash
python3 infra/scripts/mlops/train.py --training "$out/dataset/training.json" --evaluation "$out/dataset/evaluation.json" --output-dir "$out/release"
```

Look at: `$out/release/model-release.json`. Partial: run on its own, this step records the dataset
as `unversioned-fixture`; only `pipeline.py` (step 6) links the release to the dataset manifest.

### 3. Evaluate

[`evaluate.py`](infra/scripts/mlops/evaluate.py) scores the saved predictions against the
thresholds in the manifest and checks the model digest and dataset lineage. By default it reads the
checked-in [release manifest](infra/mlops/model-release.json), which references a dataset manifest.

Partial: lineage is checked only when the release references a dataset manifest. You can add
`--manifest "$out/release/model-release.json"` to evaluate the model from step 2, but that release
has no such reference, so its `dataset_lineage` check reports a pass without verifying anything.
For a new release with verified lineage, use the pipeline run in step 6.

```bash
python3 infra/scripts/mlops/evaluate.py
```

Look at: `checks`, `release_gate` and `promotion_blockers` in the printed report. The gate can pass
while `promotion_eligible` stays `false`: no human approval or production evidence is recorded.

### 4. Registry

[`registry.py`](infra/scripts/mlops/registry.py) verifies the model digest and copies the model and
manifest into a versioned folder, refusing to overwrite a version with different content. Partial:
the registry is a local directory, not a hosted service, and `register` does not itself require the
evaluation gate to pass (`pipeline.py` does).

```bash
python3 infra/scripts/mlops/registry.py register --manifest "$out/release/model-release.json" --registry-dir "$out/registry"
```

Look at: `$out/registry/index.json`.

### 5. Serve

[`serve.py`](infra/scripts/mlops/serve.py) serves one model file over HTTP on localhost, with
`/predict`, `/readyz` and `/metrics`. Partial: it is a local server with no authentication or
deployment, and it loads the file it is given rather than looking it up in the registry index.

```bash
python3 infra/scripts/mlops/serve.py --model infra/mlops/artifacts/solo-empire-central-assistant/0.2.0/model.json --host 127.0.0.1 --port 8081
```

It runs until Ctrl+C. From a second shell:

```bash
curl -s -X POST http://127.0.0.1:8081/predict -d '{"text": "urgent please reply"}'
curl -s http://127.0.0.1:8081/metrics
```

Look at: `prediction` and `scores` in the response, and the request counters in `/metrics`.

### 6. Monitor

[`monitor.py`](infra/scripts/mlops/monitor.py) compares the label distribution of two prediction
files and reports drift as a PSI (population stability index) value. Simulated: there is no live
traffic, and the server's predictions are not recorded. [`pipeline.py`](infra/scripts/mlops/pipeline.py),
which runs every stage except serve, creates the inputs: the baseline is the training labels and
the "current" file is the evaluation predictions.

```bash
python3 infra/scripts/mlops/pipeline.py --dataset-manifest infra/mlops/dataset-contract.json --output-dir "$out/pipeline" --registry-dir "$out/pipeline-registry"
python3 infra/scripts/mlops/monitor.py --predictions "$out/pipeline/predictions.json" --baseline "$out/pipeline/baseline_predictions.json"
```

Look at: `psi` and `drift_status`. The pipeline also writes `$out/pipeline/staging-dry-run.json`
from [`staging.py`](infra/scripts/mlops/staging.py), a rehearsal that always reports `blocked` and
deploys nothing.

### What this project does not show

- Model quality on real data: training and evaluation use a few synthetic English rows, so a
  passing gate shows that the pipeline works, not that the model is useful.
- A production deployment, a hosted registry or a provisioned staging environment.
- Monitoring of live traffic, alerting or automatic retraining. The Prometheus/Grafana config is in
  `homelab`, not here.
- Training at scale, GPU use or an LLM.

## ทดสอบ

```bash
python3 infra/tests/mlops/mlops_pipeline_test.py
```
