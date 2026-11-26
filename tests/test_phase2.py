"""Phase 2 verification suite: optimizer math, SQLite SHA-256 audit chain, and FastAPI endpoints."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from engine.audit import resolve_audit_db_path, verify_audit_chain
from engine.optimizer import simulate_optimizations
from engine.telemetry import generate_telemetry, records_to_csv


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_audit.db"
    previous = getattr(app.state, "audit_db_path", None)
    app.state.audit_db_path = db_file
    try:
        with TestClient(app) as tc:
            yield tc
    finally:
        app.state.audit_db_path = previous


class TestOptimizerEngine:
    def test_enterprise_saas_savings_in_28_to_36_pct_band(self) -> None:
        records = generate_telemetry("enterprise_saas")
        sim = simulate_optimizations(records)

        assert 28.0 <= sim.savings_pct <= 36.0
        assert sim.optimized_monthly_run_rate_usd < sim.current_monthly_run_rate_usd
        assert sim.annual_savings_usd == pytest.approx(sim.monthly_savings_usd * 12.0, abs=0.2)
        assert 0.0 <= sim.sla_headroom_score <= 100.0

        categories = {r.category for r in sim.recommendations}
        assert "terminate_zombie" in categories
        assert "downsize" in categories
        assert "commitment_ri" in categories

    def test_ml_training_cluster_recommends_spot_shift(self) -> None:
        records = generate_telemetry("ml_training_cluster")
        sim = simulate_optimizations(records)

        spot_recs = [r for r in sim.recommendations if r.category == "commitment_spot"]
        assert len(spot_recs) >= 1
        for rec in spot_recs:
            assert 58.0 <= rec.savings_pct <= 62.0

    def test_toggling_recommendations_updates_savings_math(self) -> None:
        records = generate_telemetry("enterprise_saas")
        full_sim = simulate_optimizations(records)
        none_sim = simulate_optimizations(records, selected_rec_ids=[])

        assert none_sim.monthly_savings_usd == 0.0
        assert none_sim.annual_savings_usd == 0.0
        assert none_sim.savings_pct == 0.0
        assert none_sim.optimized_monthly_run_rate_usd == none_sim.current_monthly_run_rate_usd
        assert none_sim.sla_headroom_score == 100.0

        top_rec = full_sim.recommendations[0]
        single_sim = simulate_optimizations(records, selected_rec_ids=[top_rec.rec_id])
        assert single_sim.selected_rec_ids == [top_rec.rec_id]
        assert 0.0 < single_sim.monthly_savings_usd < full_sim.monthly_savings_usd
        assert single_sim.annual_savings_usd == pytest.approx(
            single_sim.monthly_savings_usd * 12.0, abs=0.2
        )


class TestFastApiEndpointsAndAudit:
    def test_health_presets_and_console_html(self, client: TestClient) -> None:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        presets = client.get("/v1/presets")
        assert presets.status_code == 200
        ids = [p["id"] for p in presets.json()["presets"]]
        assert ids == ["enterprise_saas", "runaway_spike", "ml_training_cluster"]

        root = client.get("/")
        assert root.status_code == 200
        assert "CloudPulse FinOps" in root.text
        assert "spend-chart" in root.text
        assert "/v1/simulate" in root.text

    def test_analyze_json_presets(self, client: TestClient) -> None:
        resp_saas = client.post("/v1/analyze", json={"preset": "enterprise_saas"})
        assert resp_saas.status_code == 200
        body_saas = resp_saas.json()
        assert body_saas["source"] == "preset:enterprise_saas"
        assert 28.0 <= body_saas["kpis"]["savings_pct"] <= 36.0
        assert body_saas["kpis"]["active_anomaly_count"] == 0
        assert len(body_saas["hourly_timeline"]) == 720
        assert len(body_saas["recommendations"]) >= 6

        resp_spike = client.post("/v1/analyze", json={"preset": "runaway_spike"})
        assert resp_spike.status_code == 200
        body_spike = resp_spike.json()
        assert body_spike["kpis"]["active_anomaly_count"] == 2
        assert body_spike["kpis"]["total_anomaly_excess_usd"] > 300.0

    def test_analyze_multipart_csv_upload_and_error(self, client: TestClient) -> None:
        sample_csv = records_to_csv(generate_telemetry("enterprise_saas", hours=48))
        resp_ok = client.post(
            "/v1/analyze",
            files={"file": ("custom_cur.csv", sample_csv.encode("utf-8"), "text/csv")},
        )
        assert resp_ok.status_code == 200
        assert resp_ok.json()["source"] == "csv:custom_cur.csv"
        assert resp_ok.json()["telemetry_stats"]["hour_count"] == 48

        resp_bad = client.post(
            "/v1/analyze",
            files={"file": ("broken.csv", b"bad,header\n1,2\n", "text/csv")},
        )
        assert resp_bad.status_code == 400

    def test_simulate_and_audit_hash_chain_integrity(self, client: TestClient) -> None:
        analyze_resp = client.post("/v1/analyze", json={"preset": "enterprise_saas"})
        all_rec_ids = [r["rec_id"] for r in analyze_resp.json()["recommendations"]]

        # Simulation 1: apply all recommendations
        sim1 = client.post(
            "/v1/simulate",
            json={"preset": "enterprise_saas", "selected_rec_ids": all_rec_ids},
        )
        assert sim1.status_code == 200
        s1 = sim1.json()
        assert s1["audit_integrity"]["chain_valid"] is True
        assert s1["audit_integrity"]["total_entries"] == 1
        assert 28.0 <= s1["kpis"]["savings_pct"] <= 36.0

        # Simulation 2: apply only first 2 recommendations
        subset = all_rec_ids[:2]
        sim2 = client.post(
            "/v1/simulate",
            json={"preset": "enterprise_saas", "selected_rec_ids": subset},
        )
        assert sim2.status_code == 200
        s2 = sim2.json()
        assert s2["kpis"]["annual_savings_usd"] < s1["kpis"]["annual_savings_usd"]
        assert s2["audit_entry"]["prev_hash"] == s1["audit_entry"]["entry_hash"]
        assert s2["audit_integrity"]["chain_valid"] is True
        assert s2["audit_integrity"]["total_entries"] == 2

        # Simulation 3: clear all
        sim3 = client.post(
            "/v1/simulate",
            json={"preset": "enterprise_saas", "selected_rec_ids": []},
        )
        assert sim3.status_code == 200
        s3 = sim3.json()
        assert s3["kpis"]["annual_savings_usd"] == 0.0
        assert s3["audit_entry"]["prev_hash"] == s2["audit_entry"]["entry_hash"]

        # GET /v1/audit returns newest-first and valid chain
        audit_resp = client.get("/v1/audit?limit=10")
        assert audit_resp.status_code == 200
        audit_data = audit_resp.json()
        assert audit_data["chain_valid"] is True
        assert audit_data["total_entries"] == 3
        assert audit_data["verified_entries"] == 3
        assert [e["id"] for e in audit_data["entries"]] == [3, 2, 1]

        # Tamper with row #2 directly in SQLite and verify detection
        db_path = app.state.audit_db_path
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                "UPDATE simulation_audit SET annual_savings_usd = 999999.0 WHERE id = 2"
            )
            conn.commit()

        chain_valid, total, verified, broken_ids = verify_audit_chain(db_path=db_path)
        assert chain_valid is False
        assert total == 3
        assert verified == 2
        assert broken_ids == [2]

        tampered_resp = client.get("/v1/audit")
        assert tampered_resp.status_code == 200
        assert tampered_resp.json()["chain_valid"] is False
        assert tampered_resp.json()["broken_entry_ids"] == [2]

    def test_vercel_env_resolves_tmp_audit_db(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VERCEL", "1")
        resolved = resolve_audit_db_path()
        assert resolved == Path("/tmp/cloudpulse_audit.db")
