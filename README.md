# CloudPulse FinOps

**Multi-Cloud Cost Anomaly Detection, Resource Right-Sizing & Commitment Optimization Engine**

CloudPulse FinOps is a lightweight, serverless-ready cloud cost intelligence platform built on **FastAPI**, **pure NumPy**, **SQLite**, and a **high-DPI HTML5 Canvas** daylight console. Engineered with zero heavy ML dependencies (`torch`, `scipy`, `pandas`, `scikit-learn` excluded), it stays well under Vercel's **45 MB** serverless runtime constraint while delivering sub-50ms interactive analysis and simulation.

---

## Architecture

```text
CloudPulse-FinOps/
├── api/
│   └── index.py             # Vercel Python serverless entrypoint re-exporting app
├── app/
│   └── main.py              # FastAPI REST API + static console delivery
├── engine/
│   ├── telemetry.py         # 720h multi-cloud CUR generator & strict CSV parser
│   ├── anomaly.py           # Pure-NumPy 168h seasonal decomposition, MAD Z-Score & 30d forecast
│   ├── optimizer.py         # p95 right-sizing, zombie detection & RI/Spot commitment simulator
│   └── audit.py             # SQLite SHA-256 hash-chained simulation ledger (/tmp fallback on Vercel)
├── static/
│   └── index.html           # Daylight FinOps Command Center (Canvas chart + live action table)
├── tests/
│   ├── test_phase1.py       # Telemetry, CSV validation, MAD anomaly & 30d forecast tests
│   ├── test_phase2.py       # Optimizer math, FastAPI endpoints & SHA-256 tamper detection tests
│   └── test_phase3.py       # Vercel config, bundle gate, /tmp fallback & <50ms latency tests
├── .github/workflows/ci.yml # CI regression + serverless dependency gate
├── Dockerfile               # Containerized uvicorn runtime
├── vercel.json              # Vercel Python serverless routing (maxDuration: 60s)
├── requirements.txt         # fastapi, uvicorn, numpy, python-multipart
└── requirements-dev.txt     # + pytest, httpx
```

---

## Core Algorithms

### 1. 168-Hour Seasonal Decomposition & MAD Modified Z-Score (`engine/anomaly.py`)
- **Seasonal Baseline:** Each hourly spend series (aggregate and per-resource) is mapped onto a **168-hour (`7 × 24`) hour-of-week profile** using **bucket medians** so late-month billing surges cannot pollute baseline expectations.
- **Residual Anomaly Scoring:** Relative seasonal residuals are scored with the **Iglewicz–Hoaglin Modified Z-Score** (`threshold = 3.5`, `0.6745 * (r - median(r)) / MAD`, with a `1.5%` relative noise floor and `1.15x` minimum surge multiplier to prevent diurnal jitter false positives):
  - Flags contiguous surge windows (`AnomalyEvent` and `AggregateAnomalyWindow`).
  - Isolates the exact offending `resource_id`, excess hourly/total dollar impact (`+$X`), peak multiplier (e.g., `4.8x`), and utilization-aware root-cause summary.
- **30-Day Forward Spend Projection:** Rolls the clean 168-hour seasonal profile forward 30 days (`720` hours) with horizon-scaled **95% confidence intervals** (`±1.96 × σ_daily`).

### 2. Resource Right-Sizing & Commitment Optimization (`engine/optimizer.py`)
Evaluates per-resource `p95` CPU, `p95` Memory, and cost/utilization stability against an enterprise cloud instance catalog (`t3.*`, `m5.*`, `m6i.*`, `c6i.*`, `g5.*`, `db.r6g.*`, `db.m6i.*`, `n2-standard-*`):
- **Zombie Resource Termination:** `< 3%` average CPU across `7+` days (`168+` hours) -> `100%` decommissioning savings.
- **Instance / Tier Downsizing:** `p95 CPU < 25%` and `p95 Memory < 35%` -> recommends exact smaller catalog tier (~50% savings).
- **1-Year Reserved / Spot Commitment Shift:** Steady 24/7 baselines (`CV_cost < 0.05`) qualify for `38%–40%` 1-Year Reserved savings; bursty high-CPU batch workloads (`CV_cpu >= 0.40`, `p95 CPU >= 75%`) qualify for `58%–60%` Spot Fleet savings.
- **Live Simulation:** `simulate_optimizations(records, selected_rec_ids)` recalculates run-rate KPIs, SLA headroom (`0–100`), and the hourly optimized spend overlay on every checkbox toggle.

### 3. Tamper-Evident Audit Ledger (`engine/audit.py`)
Every `/v1/simulate` call appends a canonical JSON payload linked to `prev_hash` and hashed with **SHA-256** in SQLite (`simulation_audit`), automatically resolving to `/tmp/cloudpulse_audit.db` when `VERCEL` is set.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive Daylight FinOps Console (`static/index.html`) |
| `GET` | `/health` | Service health and version check |
| `GET` | `/v1/presets` | Lists built-in multi-cloud telemetry scenarios |
| `POST` | `/v1/analyze` | Analyzes a JSON `{"preset": "..."}` or multipart `.csv` CUR upload |
| `POST` | `/v1/simulate` | Applies `selected_rec_ids`, updates KPIs/curve, and appends SHA-256 audit row |
| `GET` | `/v1/audit` | Returns recent simulation ledger rows and full chain verification status |

---

## Scenario Benchmarks & Latency

Measured across 30 days (`720` hourly intervals × `12` multi-cloud resources = `8,640` CUR records):

| Preset Scenario | Current Run-Rate | Optimized Run-Rate | Annual Savings | Savings % | Critical Anomalies |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `enterprise_saas` | `$8,095.81/mo` | `$5,283.81/mo` | `+$33,743.92/yr` | `34.73%` | `0` (`+$0.00`) |
| `runaway_spike` | `$8,481.87/mo` | `$5,669.88/mo` | `+$33,743.92/yr` | `33.15%` | `2` (`+$386.26`, 36h ~4.8x surge) |
| `ml_training_cluster` | `$8,036.81/mo` | `$4,002.04/mo` | `+$48,417.22/yr` | `50.20%` | `0` (`+$0.00`) |

- **API Execution Latency (`TestClient`):** `/v1/analyze` ~`6.9 ms`, `/v1/simulate` ~`30.4 ms` (both strictly `< 50 ms`).
- **Runtime Dependencies:** Only `fastapi`, `uvicorn`, `numpy`, and `python-multipart`.

---

## Local Quickstart & Verification

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\pytest -v
.venv\Scripts\uvicorn app.main:app --reload --port 8000
```

Or run via Docker:

```bash
docker build -t cloudpulse-finops .
docker run -p 8000:8000 cloudpulse-finops
```
