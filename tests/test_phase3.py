"""Phase 3 verification suite: Vercel config, /tmp audit DB fallback, CI gate & latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from engine.audit import resolve_audit_db_path

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestDeploymentAndBundleGate:
    def test_vercel_json_valid_and_routes_to_app_main(self) -> None:
        vercel_path = ROOT_DIR / "vercel.json"
        assert vercel_path.exists()
        cfg = json.loads(vercel_path.read_text(encoding="utf-8"))

        assert cfg["version"] == 2
        assert len(cfg["builds"]) == 1
        build = cfg["builds"][0]
        assert build["src"] == "app/main.py"
        assert build["use"] == "@vercel/python"
        assert build["config"]["maxDuration"] == 60

        assert {"src": "/(.*)", "dest": "app/main.py"} in cfg["routes"]

    def test_requirements_txt_excludes_heavy_ml_packages(self) -> None:
        reqs_path = ROOT_DIR / "requirements.txt"
        reqs = [
            line.strip().lower()
            for line in reqs_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert set(reqs) == {"fastapi", "uvicorn[standard]", "numpy", "python-multipart"}
        forbidden = {"torch", "scipy", "pandas", "scikit-learn", "sklearn", "tensorflow"}
        for pkg in forbidden:
            assert not any(pkg in r for r in reqs)

    def test_vercel_env_tmp_sqlite_fallback(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("VERCEL", "1")
        resolved = resolve_audit_db_path()
        assert resolved == Path("/tmp/cloudpulse_audit.db")

        # Verify default (non-VERCEL) resolves locally
        monkeypatch.delenv("VERCEL", raising=False)
        assert resolve_audit_db_path() == Path("cloudpulse_audit.db")
        assert resolve_audit_db_path(tmp_path / "custom.db") == tmp_path / "custom.db"


class TestEndToEndLatency:
    def test_sub_50ms_analyze_and_simulate_latency(self, tmp_path: Path) -> None:
        db_file = tmp_path / "latency_audit.db"
        previous = getattr(app.state, "audit_db_path", None)
        app.state.audit_db_path = db_file
        try:
            with TestClient(app) as client:
                # Warm up FastAPI router & preset cache once
                warm_a = client.post("/v1/analyze", json={"preset": "enterprise_saas"})
                assert warm_a.status_code == 200
                rec_ids = [r["rec_id"] for r in warm_a.json()["recommendations"]]
                warm_s = client.post(
                    "/v1/simulate",
                    json={"preset": "enterprise_saas", "selected_rec_ids": rec_ids},
                )
                assert warm_s.status_code == 200

                # Measure median over 3 iterations to avoid transient OS scheduler jitter
                analyze_times_ms: list[float] = []
                simulate_times_ms: list[float] = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    r_a = client.post("/v1/analyze", json={"preset": "enterprise_saas"})
                    t1 = time.perf_counter()
                    r_s = client.post(
                        "/v1/simulate",
                        json={"preset": "enterprise_saas", "selected_rec_ids": rec_ids[:3]},
                    )
                    t2 = time.perf_counter()
                    assert r_a.status_code == 200
                    assert r_s.status_code == 200
                    analyze_times_ms.append((t1 - t0) * 1000.0)
                    simulate_times_ms.append((t2 - t1) * 1000.0)

                median_analyze_ms = sorted(analyze_times_ms)[1]
                median_simulate_ms = sorted(simulate_times_ms)[1]
                assert median_analyze_ms < 50.0, f"/v1/analyze took {median_analyze_ms:.2f}ms"
                assert median_simulate_ms < 50.0, f"/v1/simulate took {median_simulate_ms:.2f}ms"
        finally:
            app.state.audit_db_path = previous
