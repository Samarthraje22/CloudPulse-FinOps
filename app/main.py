"""FastAPI backend for CloudPulse FinOps anomaly detection, optimization & audit log."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.anomaly import ROBUST_SIGMA_FACTOR, analyze_spend_anomalies
from engine.audit import get_audit_log, record_simulation_audit, verify_audit_chain
from engine.optimizer import simulate_optimizations
from engine.telemetry import (
    HOURS_PER_MONTH,
    PRODUCTION_FLEET,
    SCENARIO_PRESETS,
    TelemetryRecord,
    generate_telemetry,
    parse_cur_csv,
)

APP_CONSOLE_HTML_PATH = Path(__file__).resolve().parent / "console.html"
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

PRESET_METADATA = [
    {
        "id": "enterprise_saas",
        "label": "Enterprise SaaS",
        "description": (
            "Steady multi-cloud production fleet with 4 over-provisioned compute/DB tiers, "
            "2 idle zombie resources (~33% recoverable waste), and 0 billing spikes."
        ),
        "hours": HOURS_PER_MONTH,
        "resource_count": len(PRODUCTION_FLEET),
    },
    {
        "id": "runaway_spike",
        "label": "Runaway Spike Incident",
        "description": (
            "Injects a 4.8x NAT egress & GPU batch surge during the final 36 hours "
            "triggered by a runaway pipeline."
        ),
        "hours": HOURS_PER_MONTH,
        "resource_count": len(PRODUCTION_FLEET),
    },
    {
        "id": "ml_training_cluster",
        "label": "ML Training Cluster",
        "description": (
            "Bursty high-CPU daily training runs suited for Spot vs. On-Demand "
            "commitment savings simulation."
        ),
        "hours": HOURS_PER_MONTH,
        "resource_count": len(PRODUCTION_FLEET),
    },
]

app = FastAPI(
    title="CloudPulse FinOps",
    description="Multi-Cloud Cost Anomaly Detection, Resource Right-Sizing & Commitment Engine",
    version="0.2.0",
)
app.state.audit_db_path = None


class SimulateRequest(BaseModel):
    """Payload for applying selected FinOps optimization recommendations."""

    preset: str = Field(default="enterprise_saas")
    csv_text: str | None = Field(default=None)
    selected_rec_ids: list[str] | None = Field(default=None)
    source: str | None = Field(default=None)


@lru_cache(maxsize=8)
def _cached_preset_telemetry(preset: str) -> tuple[TelemetryRecord, ...]:
    return tuple(generate_telemetry(preset=preset))


def _resolve_telemetry(
    *,
    preset: str | None = None,
    csv_text: str | None = None,
    source_label: str | None = None,
) -> tuple[list[TelemetryRecord] | tuple[TelemetryRecord, ...], str]:
    if csv_text is not None:
        records = parse_cur_csv(csv_text)
        return records, source_label or "csv:custom_upload.csv"
    chosen = preset or "enterprise_saas"
    if chosen not in SCENARIO_PRESETS:
        raise ValueError(
            f"Unknown preset '{chosen}'. Valid presets: {', '.join(SCENARIO_PRESETS)}"
        )
    return _cached_preset_telemetry(chosen), f"preset:{chosen}"


def _build_hourly_timeline(
    anomaly_dict: dict[str, Any],
    optimization_dict: dict[str, Any],
) -> list[dict[str, Any]]:
    """Combine seasonal baseline, 95% confidence band, actual spend, and optimized overlay."""
    hourly_series = anomaly_dict["hourly_series"]
    opt_by_ts = {pt["timestamp"]: pt["optimized_usd"] for pt in optimization_dict["hourly_curve"]}

    clean_resids = np.array(
        [pt["residual_usd"] for pt in hourly_series if not pt["is_anomaly"]],
        dtype=np.float64,
    )
    if clean_resids.size == 0:
        clean_resids = np.array([pt["residual_usd"] for pt in hourly_series], dtype=np.float64)

    med_r = float(np.median(clean_resids))
    mad = float(np.median(np.abs(clean_resids - med_r)))
    sigma_h = max(
        ROBUST_SIGMA_FACTOR * mad,
        0.025 * float(np.mean([pt["baseline_usd"] for pt in hourly_series])),
    )
    band_half = 1.96 * sigma_h

    timeline: list[dict[str, Any]] = []
    for pt in hourly_series:
        base_val = float(pt["baseline_usd"])
        timeline.append(
            {
                "timestamp": pt["timestamp"],
                "actual_usd": pt["actual_usd"],
                "baseline_usd": pt["baseline_usd"],
                "optimized_usd": opt_by_ts.get(pt["timestamp"], pt["actual_usd"]),
                "band_lower_95_usd": round(max(0.0, base_val - band_half), 4),
                "band_upper_95_usd": round(base_val + band_half, 4),
                "modified_z": pt["modified_z"],
                "is_anomaly": pt["is_anomaly"],
            }
        )
    return timeline


@app.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "CloudPulse FinOps",
        "version": "0.2.0",
    }


@app.get("/v1/presets")
def list_presets() -> dict[str, Any]:
    return {"presets": PRESET_METADATA}


@lru_cache(maxsize=8)
def _cached_preset_analysis(preset: str) -> dict[str, Any]:
    records = _cached_preset_telemetry(preset)
    anomaly_result = analyze_spend_anomalies(records).to_dict()
    optimization_result = simulate_optimizations(records).to_dict()
    timeline = _build_hourly_timeline(anomaly_result, optimization_result)
    unique_resources = len({r.resource_id for r in records})
    unique_hours = len(anomaly_result["hourly_series"])

    return {
        "source": f"preset:{preset}",
        "telemetry_stats": {
            "total_records": len(records),
            "resource_count": unique_resources,
            "hour_count": unique_hours,
        },
        "kpis": {
            "current_monthly_run_rate_usd": optimization_result["current_monthly_run_rate_usd"],
            "optimized_monthly_run_rate_usd": optimization_result["optimized_monthly_run_rate_usd"],
            "monthly_savings_usd": optimization_result["monthly_savings_usd"],
            "annual_savings_usd": optimization_result["annual_savings_usd"],
            "savings_pct": optimization_result["savings_pct"],
            "sla_headroom_score": optimization_result["sla_headroom_score"],
            "active_anomaly_count": len(anomaly_result["critical_anomalies"]),
            "total_anomaly_excess_usd": anomaly_result["total_excess_spend_usd"],
        },
        "anomalies": anomaly_result["anomalies"],
        "critical_anomalies": anomaly_result["critical_anomalies"],
        "aggregate_anomalies": anomaly_result["aggregate_anomalies"],
        "forecast": anomaly_result["forecast"],
        "recommendations": optimization_result["recommendations"],
        "selected_rec_ids": optimization_result["selected_rec_ids"],
        "hourly_timeline": timeline,
    }


@app.post("/v1/analyze")
async def analyze_telemetry(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "").lower()
    preset: str | None = None
    csv_text: str | None = None
    source_label: str | None = None

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        uploaded = form.get("file")
        if uploaded is not None and hasattr(uploaded, "read"):
            raw_bytes = await uploaded.read()
            try:
                csv_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=400, detail="Uploaded CSV must be valid UTF-8 text."
                ) from exc
            filename = getattr(uploaded, "filename", None) or "upload.csv"
            source_label = f"csv:{filename}"
        else:
            raw_preset = form.get("preset")
            preset = str(raw_preset) if raw_preset else "enterprise_saas"
    else:
        raw_body = await request.body()
        if not raw_body.strip():
            preset = "enterprise_saas"
        else:
            try:
                payload = json.loads(raw_body)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc
            if not isinstance(payload, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object.")
            csv_text = payload.get("csv_text")
            preset = payload.get("preset", "enterprise_saas")

    if csv_text is None:
        chosen = preset or "enterprise_saas"
        if chosen not in SCENARIO_PRESETS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown preset '{chosen}'. Valid presets: {', '.join(SCENARIO_PRESETS)}",
            )
        return _cached_preset_analysis(chosen)

    try:
        records, resolved_source = _resolve_telemetry(
            preset=preset,
            csv_text=csv_text,
            source_label=source_label,
        )
        anomaly_result = analyze_spend_anomalies(records).to_dict()
        optimization_result = simulate_optimizations(records).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    timeline = _build_hourly_timeline(anomaly_result, optimization_result)
    unique_resources = len({r.resource_id for r in records})
    unique_hours = len(anomaly_result["hourly_series"])

    return {
        "source": resolved_source,
        "telemetry_stats": {
            "total_records": len(records),
            "resource_count": unique_resources,
            "hour_count": unique_hours,
        },
        "kpis": {
            "current_monthly_run_rate_usd": optimization_result["current_monthly_run_rate_usd"],
            "optimized_monthly_run_rate_usd": optimization_result["optimized_monthly_run_rate_usd"],
            "monthly_savings_usd": optimization_result["monthly_savings_usd"],
            "annual_savings_usd": optimization_result["annual_savings_usd"],
            "savings_pct": optimization_result["savings_pct"],
            "sla_headroom_score": optimization_result["sla_headroom_score"],
            "active_anomaly_count": len(anomaly_result["critical_anomalies"]),
            "total_anomaly_excess_usd": anomaly_result["total_excess_spend_usd"],
        },
        "anomalies": anomaly_result["anomalies"],
        "critical_anomalies": anomaly_result["critical_anomalies"],
        "aggregate_anomalies": anomaly_result["aggregate_anomalies"],
        "forecast": anomaly_result["forecast"],
        "recommendations": optimization_result["recommendations"],
        "selected_rec_ids": optimization_result["selected_rec_ids"],
        "hourly_timeline": timeline,
    }


@app.post("/v1/simulate")
def simulate_finops(payload: SimulateRequest) -> dict[str, Any]:
    try:
        records, resolved_source = _resolve_telemetry(
            preset=payload.preset,
            csv_text=payload.csv_text,
            source_label=payload.source,
        )
        sim = simulate_optimizations(records, selected_rec_ids=payload.selected_rec_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db_path = getattr(app.state, "audit_db_path", None)
    audit_entry = record_simulation_audit(
        source=resolved_source,
        selected_rec_ids=sim.selected_rec_ids,
        current_monthly_usd=sim.current_monthly_run_rate_usd,
        optimized_monthly_usd=sim.optimized_monthly_run_rate_usd,
        annual_savings_usd=sim.annual_savings_usd,
        savings_pct=sim.savings_pct,
        sla_headroom_score=sim.sla_headroom_score,
        db_path=db_path,
    )
    chain_valid, total_entries, verified_entries, _ = verify_audit_chain(db_path=db_path)

    return {
        "source": resolved_source,
        "kpis": {
            "current_monthly_run_rate_usd": sim.current_monthly_run_rate_usd,
            "optimized_monthly_run_rate_usd": sim.optimized_monthly_run_rate_usd,
            "monthly_savings_usd": sim.monthly_savings_usd,
            "annual_savings_usd": sim.annual_savings_usd,
            "savings_pct": sim.savings_pct,
            "sla_headroom_score": sim.sla_headroom_score,
        },
        "selected_rec_ids": sim.selected_rec_ids,
        "recommendations": [r.to_dict() for r in sim.recommendations],
        "hourly_curve": [p.to_dict() for p in sim.hourly_curve],
        "audit_entry": audit_entry.to_dict(),
        "audit_integrity": {
            "chain_valid": chain_valid,
            "total_entries": total_entries,
            "verified_entries": verified_entries,
        },
    }


@app.get("/v1/audit")
def read_audit_log(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    db_path = getattr(app.state, "audit_db_path", None)
    snapshot = get_audit_log(limit=limit, db_path=db_path)
    return snapshot.to_dict()


@app.get("/", include_in_schema=False)
@app.get("/index.py", include_in_schema=False)
def serve_console() -> HTMLResponse:
    candidates = (
        APP_CONSOLE_HTML_PATH,
        INDEX_HTML_PATH,
        Path.cwd() / "static" / "index.html",
    )
    for html_path in candidates:
        if html_path.is_file():
            return HTMLResponse(html_path.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="Console frontend not found.")
