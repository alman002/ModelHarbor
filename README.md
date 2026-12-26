# ModelHarbor

[![Verify and package](https://github.com/alman002/ModelHarbor/actions/workflows/ci.yml/badge.svg)](https://github.com/alman002/ModelHarbor/actions/workflows/ci.yml)

**A local model release console.** Train three scikit-learn regressors, inspect their MLflow runs, promote the validation winner, then roll back and watch the *same* input recover its previous prediction. Built for engineers learning how a model becomes a versioned service, not for medical use.

![Real browser capture of the release console with validation scores and a versioned probe](docs/console.png)

### Run it

From a fresh checkout on macOS (including Apple Silicon) or Linux, with Python 3.12 and pip:

```bash
git clone https://github.com/alman002/ModelHarbor.git
cd ModelHarbor
./run.sh
```

Open **http://127.0.0.1:8788**. First launch installs CPU dependencies and trains once. The built-in benchmark needs **no separate dataset download**; the two compressed source files bundled with scikit-learn 1.8.0 total 8,123 bytes. Later launches reuse the local experiments and deployment history. Set `PORT` to change the port, `MODELHARBOR_PYTHON` for an explicit interpreter, and `MODELHARBOR_HOME` for an independent workspace. Stop with Ctrl+C. Python 3.12 is the tested version. If 3.12 is installed through uv, the launcher can find that existing interpreter without changing your system Python.

**Try it:** note the initial prediction (149.70), click **Promote winner** (190.20), then **Roll back** (149.70 again). The deployment revision increases on both transitions; the model version and MLflow run ID return to their exact earlier values. Expand *Inspect tracked run* to query the underlying MLflow store.

![Eight-second screen recording of a real browser promotion and rollback](docs/workflow.gif)

**Container alternative:** `docker compose up --build --wait` serves the same loopback address, runs as a non-root user and persists state in a named volume. `docker compose down` stops without deleting that volume. Do not expose this single-user demo to a network.

### What is actually measured?

The protocol is fixed before fitting: seed 41, 264 train / 89 validation / 89 test rows. Start with *unscaled* features and fit standardization only on training rows. Fit each candidate on those 264 rows. Select the lowest validation MAE; break ties by version. Evaluate only that frozen winner on the held-out test set; do **not** use test MAE to choose a candidate or a profile. The baseline is the mean of the **training** targets.

| Profile | Mean · val MAE | Ridge · val MAE | Forest · val MAE | Winner test MAE |
|---|---:|---:|---:|---:|
| Demo, 48 trees | 61.921 | 49.128 | **46.173** | 48.980 |
| Full, 256 trees | 61.921 | 49.128 | **47.001** | 49.108 |

Measured on Linux x86-64 CPU with Python 3.12 and scikit-learn 1.8.0. More trees did **not** improve these errors. The two preset profiles use the same split; they are not independent replications. One small random split gives no guarantee about deployment performance. [Demo results](benchmarks/demo.json) · [Full results](benchmarks/full.json) · [Model card](docs/MODEL_CARD.md).

```bash
# After ./run.sh has installed dependencies (use a second terminal):
.venv/bin/python -m modelharbor.experiment --profile full --home .modelharbor-full --report /tmp/harbor-full.json
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

### From experiment to deployment

```mermaid
flowchart LR
  D[Built-in numerical benchmark] --> S[Fixed train / validation / test]
  S --> T[Train-only scaler + 3 candidates]
  T --> V[Validation MAE gate]
  V --> H[Winner-only holdout report]
  T --> M[MLflow SQLite: runs + JSON artifacts]
  M --> A[Verified local model snapshots]
  V --> R[SQLite release pointer + ledger]
  A --> F[FastAPI inference]
  R --> F
  F --> U[Local browser console]
```

**Promotion** requires the validation winner to reduce the active model's validation MAE by **at least 1.0**. No automatic promotion on startup: v1 serves initially. A successful release atomically swaps active and previous pointers and appends a ledger record. Rollback restores the previous immutable snapshot without refitting. A stale deployment revision, duplicate promotion or missing previous deployment returns HTTP 409. This is a one-step rollback, not an arbitrary history rewrite.

**Tracking vs serving:** MLflow's actual `MlflowClient` logs named runs, parameters, metrics and model JSON artifacts to a local tracking database and artifact directory. The *deployment registry* is our own small SQLite transaction, not the MLflow Model Registry. The service serves immutable numeric JSON snapshots (not pickles) and verifies their recorded SHA-256 at startup. All exported estimators' predictions are checked against scikit-learn on the validation data. A model ID like v3 is scoped to **one experiment workspace**; a run ID identifies its training run.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness, active version and deployment revision |
| `GET /api/status` | Candidate scores, selection, current pointers and last 20 deployment events |
| `GET /api/runs/v3` | Query the actual MLflow run (including logged parameters) |
| `POST /api/predict` | JSON with ten **already standardized, synthetic** numbers in [-8,8]; returns numeric prediction, version, run ID, revision |
| `POST /api/deployment/promote` or `/rollback` | JSON with the observed integer `revision` |
| `GET /docs` | Interactive FastAPI schema |

```bash
curl -s http://127.0.0.1:8788/api/predict -H 'Content-Type: application/json' \
  -d '{"features":[0.3,-0.5,0.6,0,0.2,-0.2,0.1,0.3,0.4,-0.3]}'
```

Only fictional probe presets are shown in the UI. Do not submit names, records or patient measurements. Input vectors are not persisted. No cloud, API key, external CDN, clinical validation, authentication, automatic monitoring or multi-host synchronization. The local unencrypted database belongs on a trusted machine. A checksum detects accidental artifact drift, not a hostile local administrator.

### Verification, packaging and further reading

The [test suite](tests/test_release.py) checks split isolation, model export parity, real MLflow logging, typed input, rejected transitions and exact restoration after a **service restart**. A live-HTTP [smoke test](scripts/http_smoke.py) exercises the same route in Docker CI. Each push tests Linux, builds and exercises the Compose stack, and uploads the measured full-profile JSON. The native Apple Silicon check uses the same 14 tests and live HTTP smoke on an M4 MacBook Air; a hosted macOS runner is not required. A `v*` tag additionally publishes the source archive to GitHub Releases only after all jobs pass. The [capture script](scripts/capture.py) records the real web app.

[Russian walkthrough and exercises](docs/LEARNING_RU.md) · [Implementation map](modelharbor) · [Data & licenses](docs/DATA.md). Original code: [MIT](LICENSE).
