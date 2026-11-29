"""Phase 3 verification suite: Vercel config, /tmp audit DB fallback, CI gate & latency."""

from __future__ import annotations

import json
import os
import time
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from engine.audit import resolve_audit_db_path

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestDeploymentAndBundleGate:
    def test_vercel_json_valid_and_routes_to_root_index(self) -> None:
        vercel_path = ROOT_DIR / "vercel.json"
        assert vercel_path.exists()
        cfg = json.loads(vercel_path.read_text(encoding="utf-8"))

        assert cfg == {}
        assert "builds" not in cfg
        assert "rewrites" not in cfg
        assert not (ROOT_DIR / "api" / "index.py").exists()

        # Verify root index.py prepends ROOT to sys.path and exposes the exact FastAPI app
        index_src = (ROOT_DIR / "index.py").read_text(encoding="utf-8")
        assert "sys.path.insert" in index_src
        from index import app as root_app

        assert root_app is app

        with TestClient(root_app) as client:
            r_alias = client.get("/index.py")
            assert r_alias.status_code == 200
            assert "text/html" in r_alias.headers["content-type"]
            assert "CloudPulse FinOps" in r_alias.text

    def test_pyproject_toml_declares_runtime_dependencies(self) -> None:
        pyproject_path = ROOT_DIR / "pyproject.toml"
        assert pyproject_path.exists()
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        deps = [d.lower() for d in data["project"]["dependencies"]]
        assert set(deps) == {"fastapi", "uvicorn", "numpy", "python-multipart"}
        assert data["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]

    def test_requirements_txt_excludes_heavy_ml_packages(self) -> None:
        reqs_path = ROOT_DIR / "requirements.txt"
        reqs = [
            line.strip().lower()
            for line in reqs_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert set(reqs) == {"fastapi", "uvicorn", "numpy", "python-multipart"}
        forbidden = {"torch", "scipy", "pandas", "scikit-learn", "sklearn", "tensorflow"}
        for pkg in forbidden:
            assert not any(pkg in r for r in reqs)

    def test_vercel_env_tmp_sqlite_fallback(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("VERCEL", "1")
        resolved = resolve_audit_db_path()
        assert resolved == Path("/tmp/cloudpulse_audit.db")

        # Verify default (non-VERCEL) resolves locally when cwd is writable
        monkeypatch.delenv("VERCEL", raising=False)
        monkeypatch.delenv("VERCEL_ENV", raising=False)
        assert resolve_audit_db_path() == Path("cloudpulse_audit.db")
        assert resolve_audit_db_path(tmp_path / "custom.db") == tmp_path / "custom.db"

        # Verify VERCEL_ENV and read-only cwd both resolve to /tmp/cloudpulse_audit.db
        monkeypatch.setenv("VERCEL_ENV", "production")
        assert resolve_audit_db_path() == Path("/tmp/cloudpulse_audit.db")

        monkeypatch.delenv("VERCEL_ENV", raising=False)
        orig_access = os.access
        monkeypatch.setattr(
            os,
            "access",
            lambda p, m: False if str(p) == "." else orig_access(p, m),
        )
        assert resolve_audit_db_path() == Path("/tmp/cloudpulse_audit.db")

    def test_vercel_production_readonly_endpoints_return_200(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VERCEL_ENV", "production")
        orig_access = os.access
        monkeypatch.setattr(
            os,
            "access",
            lambda p, m: False if str(p) == "." else orig_access(p, m),
        )

        tmp_db = Path("/tmp/cloudpulse_audit.db")
        existed_before = tmp_db.exists()
        previous = getattr(app.state, "audit_db_path", None)
        app.state.audit_db_path = None
        root_db = ROOT_DIR / "cloudpulse_audit.db"
        root_existed_before = root_db.exists()

        try:
            with TestClient(app) as client:
                r_root = client.get("/")
                assert r_root.status_code == 200
                assert "CloudPulse FinOps" in r_root.text

                r_health = client.get("/health")
                assert r_health.status_code == 200
                assert r_health.json()["status"] == "ok"

                r_analyze = client.post("/v1/analyze", json={"preset": "enterprise_saas"})
                assert r_analyze.status_code == 200
                rec_ids = [r["rec_id"] for r in r_analyze.json()["recommendations"]]

                r_sim = client.post(
                    "/v1/simulate",
                    json={"preset": "enterprise_saas", "selected_rec_ids": rec_ids[:2]},
                )
                assert r_sim.status_code == 200
                assert r_sim.json()["audit_integrity"]["chain_valid"] is True

            assert tmp_db.exists()
            if not root_existed_before:
                assert not root_db.exists()
        finally:
            app.state.audit_db_path = previous
            if not existed_before and tmp_db.exists():
                tmp_db.unlink()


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
