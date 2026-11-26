"""Phase 1 verification suite: CUR telemetry generation, CSV validation, and NumPy MAD anomaly engine."""

from __future__ import annotations

import pytest

from engine.anomaly import analyze_spend_anomalies
from engine.telemetry import (
    HOURS_PER_MONTH,
    PRODUCTION_FLEET,
    RUNAWAY_PRIMARY_RESOURCE_ID,
    RUNAWAY_SECONDARY_RESOURCE_ID,
    RUNAWAY_SPIKE_MULTIPLIER,
    RUNAWAY_SPIKE_WINDOW_HOURS,
    SCENARIO_PRESETS,
    generate_telemetry,
    parse_cur_csv,
    records_to_csv,
)


EXPECTED_SERVICES = {
    "Compute VMs",
    "Managed PostgreSQL",
    "Kubernetes Node Pools",
    "Object Storage",
    "NAT Gateways",
}


class TestTelemetryGenerator:
    @pytest.mark.parametrize("preset", SCENARIO_PRESETS)
    def test_720_hourly_intervals_across_all_presets(self, preset: str) -> None:
        records = generate_telemetry(preset=preset)
        unique_timestamps = sorted({r.timestamp for r in records})
        unique_resources = {r.resource_id for r in records}
        unique_services = {r.service for r in records}

        assert len(unique_timestamps) == HOURS_PER_MONTH
        assert len(unique_resources) == len(PRODUCTION_FLEET) == 12
        assert len(records) == HOURS_PER_MONTH * 12
        assert unique_services == EXPECTED_SERVICES

        for rec in records:
            assert 0.0 <= rec.cpu_pct <= 100.0
            assert 0.0 <= rec.mem_pct <= 100.0
            assert rec.hourly_cost_usd > 0.0

    def test_deterministic_generation(self) -> None:
        run_a = generate_telemetry(preset="enterprise_saas", seed=42)
        run_b = generate_telemetry(preset="enterprise_saas", seed=42)
        assert run_a == run_b

    def test_invalid_preset_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown preset"):
            generate_telemetry(preset="nonexistent_preset")


class TestAnomalyDetectionAndForecast:
    def test_enterprise_saas_zero_false_positive_critical_anomalies(self) -> None:
        records = generate_telemetry(preset="enterprise_saas")
        analysis = analyze_spend_anomalies(records)

        assert len(analysis.critical_anomalies) == 0
        assert len(analysis.anomalies) == 0
        assert len(analysis.aggregate_anomalies) == 0
        assert len(analysis.seasonal_profile_168h) == 168
        assert len(analysis.hourly_series) == HOURS_PER_MONTH

        # Verify 30-day forward projection with valid 95% confidence bounds
        forecast = analysis.forecast
        assert forecast.horizon_days == 30
        assert len(forecast.daily_points) == 30
        assert 0.0 < forecast.lower_95_total_usd < forecast.projected_total_usd < forecast.upper_95_total_usd

        for day in forecast.daily_points:
            assert 0.0 <= day.lower_95_usd < day.projected_usd < day.upper_95_usd

    def test_runaway_spike_detects_36h_window_and_isolates_offenders(self) -> None:
        records = generate_telemetry(preset="runaway_spike")
        unique_timestamps = sorted({r.timestamp for r in records})
        expected_spike_start = unique_timestamps[-RUNAWAY_SPIKE_WINDOW_HOURS]
        expected_spike_end = unique_timestamps[-1]

        analysis = analyze_spend_anomalies(records)

        # Critical anomalies must be detected and isolated strictly to the injected culprits
        assert len(analysis.critical_anomalies) == 2
        flagged_ids = {ev.resource_id for ev in analysis.critical_anomalies}
        assert flagged_ids == {RUNAWAY_PRIMARY_RESOURCE_ID, RUNAWAY_SECONDARY_RESOURCE_ID}

        for ev in analysis.critical_anomalies:
            assert ev.start_timestamp == expected_spike_start
            assert ev.end_timestamp == expected_spike_end
            assert ev.duration_hours == RUNAWAY_SPIKE_WINDOW_HOURS
            assert ev.peak_multiplier == pytest.approx(RUNAWAY_SPIKE_MULTIPLIER, rel=0.12)
            assert ev.excess_total_usd > 100.0
            assert ev.excess_hourly_usd > 3.0
            assert ev.max_modified_z > 3.5
            assert ev.resource_id in ev.root_cause_summary

        # Aggregate anomaly window also aligns with final 36 hours and isolates primary resource
        assert len(analysis.aggregate_anomalies) == 1
        agg = analysis.aggregate_anomalies[0]
        assert agg.duration_hours == RUNAWAY_SPIKE_WINDOW_HOURS
        assert agg.start_timestamp == expected_spike_start
        assert agg.end_timestamp == expected_spike_end
        assert agg.primary_resource_id in flagged_ids
        assert set(agg.offending_resource_ids) == flagged_ids

    def test_ml_training_cluster_forecast_and_burst_profile(self) -> None:
        records = generate_telemetry(preset="ml_training_cluster")
        analysis = analyze_spend_anomalies(records)

        assert len(analysis.hourly_series) == HOURS_PER_MONTH
        assert analysis.forecast.horizon_days == 30
        assert analysis.forecast.projected_total_usd > 0.0
        # Recurring daily training schedule should not trigger runaway spike alarms
        assert len(analysis.critical_anomalies) == 0


class TestCustomCsvParser:
    def test_parse_valid_csv_roundtrip(self) -> None:
        sample = generate_telemetry(preset="enterprise_saas", hours=24)
        csv_payload = records_to_csv(sample)
        parsed = parse_cur_csv(csv_payload)

        assert len(parsed) == len(sample)
        assert parsed[0] == sorted(sample, key=lambda r: (r.timestamp, r.resource_id))[0]

    def test_parse_normalizes_offsets_and_sorts(self) -> None:
        csv_payload = (
            "timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd\n"
            "2026-10-05T02:00:00+02:00,Compute VMs,vm-b,m6i.large,eu-central-1,45.5,50.0,0.12\n"
            "2026-10-05T00:00:00Z,Compute VMs,vm-a,m6i.large,us-east-1,30.0,40.0,0.10\n"
        )
        parsed = parse_cur_csv(csv_payload)
        assert len(parsed) == 2
        assert parsed[0].timestamp == "2026-10-05T00:00:00Z"
        assert parsed[0].resource_id == "vm-a"
        assert parsed[1].resource_id == "vm-b"

    def test_empty_csv_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            parse_cur_csv("   \n  ")

    def test_missing_required_header_raises(self) -> None:
        bad_csv = (
            "timestamp,service,resource_id,region,cpu_pct,mem_pct,hourly_cost_usd\n"
            "2026-10-05T00:00:00Z,Compute VMs,vm-1,us-east-1,25,30,0.5\n"
        )
        with pytest.raises(ValueError, match="instance_type"):
            parse_cur_csv(bad_csv)

    def test_header_only_no_rows_raises(self) -> None:
        header_only = "timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd\n"
        with pytest.raises(ValueError, match="no telemetry data rows"):
            parse_cur_csv(header_only)

    def test_malformed_row_extra_columns_raises(self) -> None:
        bad_csv = (
            "timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd\n"
            "2026-10-05T00:00:00Z,Compute VMs,vm-1,m6i.large,us-east-1,25,30,0.5,EXTRA\n"
        )
        with pytest.raises(ValueError, match="extra column"):
            parse_cur_csv(bad_csv)

    def test_malformed_row_missing_columns_raises(self) -> None:
        bad_csv = (
            "timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd\n"
            "2026-10-05T00:00:00Z,Compute VMs,vm-1,m6i.large,us-east-1,25,30\n"
        )
        with pytest.raises(ValueError, match="missing value"):
            parse_cur_csv(bad_csv)

    def test_invalid_timestamp_raises(self) -> None:
        bad_csv = (
            "timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd\n"
            "not-a-timestamp,Compute VMs,vm-1,m6i.large,us-east-1,25,30,0.5\n"
        )
        with pytest.raises(ValueError, match="timestamp"):
            parse_cur_csv(bad_csv)

    def test_non_numeric_cost_raises(self) -> None:
        bad_csv = (
            "timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd\n"
            "2026-10-05T00:00:00Z,Compute VMs,vm-1,m6i.large,us-east-1,25,30,free\n"
        )
        with pytest.raises(ValueError, match="hourly_cost_usd"):
            parse_cur_csv(bad_csv)

    @pytest.mark.parametrize(
        "cpu,mem,cost,expected_field",
        [
            ("-5", "40", "0.5", "cpu_pct"),
            ("105", "40", "0.5", "cpu_pct"),
            ("25", "-1", "0.5", "mem_pct"),
            ("25", "120", "0.5", "mem_pct"),
            ("25", "40", "-0.01", "hourly_cost_usd"),
            ("nan", "40", "0.5", "cpu_pct"),
        ],
    )
    def test_out_of_range_numeric_fields_raise(
        self, cpu: str, mem: str, cost: str, expected_field: str
    ) -> None:
        bad_csv = (
            "timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd\n"
            f"2026-10-05T00:00:00Z,Compute VMs,vm-1,m6i.large,us-east-1,{cpu},{mem},{cost}\n"
        )
        with pytest.raises(ValueError, match=expected_field):
            parse_cur_csv(bad_csv)
