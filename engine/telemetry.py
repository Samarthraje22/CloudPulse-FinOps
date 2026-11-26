"""Cloud Cost & Usage Report (CUR) telemetry generator and CSV parser."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

import numpy as np

HOURS_PER_MONTH = 720
BASE_START_UTC = datetime(2026, 10, 5, 0, 0, tzinfo=timezone.utc)  # Monday 00:00 UTC

SCENARIO_PRESETS = (
    "enterprise_saas",
    "runaway_spike",
    "ml_training_cluster",
)

REQUIRED_CSV_COLUMNS = (
    "timestamp",
    "service",
    "resource_id",
    "instance_type",
    "region",
    "cpu_pct",
    "mem_pct",
    "hourly_cost_usd",
)

RUNAWAY_SPIKE_WINDOW_HOURS = 36
RUNAWAY_SPIKE_MULTIPLIER = 4.8
RUNAWAY_PRIMARY_RESOURCE_ID = "nat-egress-prod-us-east-1"
RUNAWAY_SECONDARY_RESOURCE_ID = "vm-gpu-batch-worker-03"


@dataclass(frozen=True)
class ResourceSpec:
    """Static definition of a simulated multi-cloud production resource."""

    service: str
    resource_id: str
    instance_type: str
    region: str
    base_hourly_cost_usd: float
    base_cpu_pct: float
    base_mem_pct: float
    diurnal_cost_amp: float
    diurnal_util_amp: float
    weekend_factor: float
    role: str  # "steady", "overprovisioned", "zombie", "gpu_batch", "nat_egress", "storage"


@dataclass(frozen=True)
class TelemetryRecord:
    """Single hourly CUR telemetry row."""

    timestamp: str
    service: str
    resource_id: str
    instance_type: str
    region: str
    cpu_pct: float
    mem_pct: float
    hourly_cost_usd: float

    def to_dict(self) -> dict[str, str | float]:
        return asdict(self)


# 12 realistic multi-cloud production resources across all 5 core services.
# Calibrated so `enterprise_saas` has:
#   - 4 over-provisioned compute/DB instances (low CPU/Mem, high hourly rate)
#   - 2 idle zombie resources (~1% CPU, continuous billing)
#   - ~32% recoverable monthly waste out of total monthly spend, 0 billing spikes.
PRODUCTION_FLEET: tuple[ResourceSpec, ...] = (
    # Compute VMs (4)
    ResourceSpec(
        service="Compute VMs",
        resource_id="ec2-api-gateway-prod-01",
        instance_type="c6i.2xlarge",
        region="us-east-1",
        base_hourly_cost_usd=0.34,
        base_cpu_pct=58.0,
        base_mem_pct=62.0,
        diurnal_cost_amp=0.10,
        diurnal_util_amp=18.0,
        weekend_factor=0.72,
        role="steady",
    ),
    ResourceSpec(
        service="Compute VMs",
        resource_id="ec2-checkout-svc-overprov-02",
        instance_type="m6i.4xlarge",
        region="us-east-1",
        base_hourly_cost_usd=0.768,
        base_cpu_pct=14.0,
        base_mem_pct=21.0,
        diurnal_cost_amp=0.0,
        diurnal_util_amp=5.0,
        weekend_factor=0.80,
        role="overprovisioned",
    ),
    ResourceSpec(
        service="Compute VMs",
        resource_id="vm-gpu-batch-worker-03",
        instance_type="g5.4xlarge",
        region="us-west-2",
        base_hourly_cost_usd=1.624,
        base_cpu_pct=64.0,
        base_mem_pct=58.0,
        diurnal_cost_amp=0.08,
        diurnal_util_amp=14.0,
        weekend_factor=0.85,
        role="gpu_batch",
    ),
    ResourceSpec(
        service="Compute VMs",
        resource_id="ec2-legacy-cron-zombie-04",
        instance_type="m5.2xlarge",
        region="eu-central-1",
        base_hourly_cost_usd=0.384,
        base_cpu_pct=1.2,
        base_mem_pct=4.5,
        diurnal_cost_amp=0.0,
        diurnal_util_amp=0.4,
        weekend_factor=1.0,
        role="zombie",
    ),
    # Managed PostgreSQL (3)
    ResourceSpec(
        service="Managed PostgreSQL",
        resource_id="rds-orders-primary-01",
        instance_type="db.r6g.xlarge",
        region="us-east-1",
        base_hourly_cost_usd=0.52,
        base_cpu_pct=54.0,
        base_mem_pct=68.0,
        diurnal_cost_amp=0.0,
        diurnal_util_amp=16.0,
        weekend_factor=0.78,
        role="steady",
    ),
    ResourceSpec(
        service="Managed PostgreSQL",
        resource_id="rds-analytics-overprov-02",
        instance_type="db.r6g.4xlarge",
        region="us-west-2",
        base_hourly_cost_usd=2.08,
        base_cpu_pct=11.5,
        base_mem_pct=19.0,
        diurnal_cost_amp=0.0,
        diurnal_util_amp=4.0,
        weekend_factor=0.82,
        role="overprovisioned",
    ),
    ResourceSpec(
        service="Managed PostgreSQL",
        resource_id="sql-staging-archive-zombie-03",
        instance_type="db.m6i.2xlarge",
        region="eastus",
        base_hourly_cost_usd=0.71,
        base_cpu_pct=0.8,
        base_mem_pct=6.0,
        diurnal_cost_amp=0.0,
        diurnal_util_amp=0.2,
        weekend_factor=1.0,
        role="zombie",
    ),
    # Kubernetes Node Pools (2)
    ResourceSpec(
        service="Kubernetes Node Pools",
        resource_id="eks-core-services-pool-01",
        instance_type="m6i.2xlarge",
        region="us-east-1",
        base_hourly_cost_usd=1.15,
        base_cpu_pct=61.0,
        base_mem_pct=66.0,
        diurnal_cost_amp=0.14,
        diurnal_util_amp=15.0,
        weekend_factor=0.75,
        role="steady",
    ),
    ResourceSpec(
        service="Kubernetes Node Pools",
        resource_id="gke-worker-overprov-pool-02",
        instance_type="n2-standard-16",
        region="us-central1",
        base_hourly_cost_usd=1.55,
        base_cpu_pct=16.5,
        base_mem_pct=22.0,
        diurnal_cost_amp=0.05,
        diurnal_util_amp=6.0,
        weekend_factor=0.80,
        role="overprovisioned",
    ),
    # Object Storage (2)
    ResourceSpec(
        service="Object Storage",
        resource_id="s3-datalake-raw-01",
        instance_type="s3-standard-ia",
        region="us-east-1",
        base_hourly_cost_usd=0.46,
        base_cpu_pct=8.0,
        base_mem_pct=12.0,
        diurnal_cost_amp=0.02,
        diurnal_util_amp=3.0,
        weekend_factor=0.92,
        role="storage",
    ),
    ResourceSpec(
        service="Object Storage",
        resource_id="gcs-media-overprov-02",
        instance_type="gcs-multi-regional",
        region="us-central1",
        base_hourly_cost_usd=0.92,
        base_cpu_pct=12.0,
        base_mem_pct=15.0,
        diurnal_cost_amp=0.03,
        diurnal_util_amp=4.0,
        weekend_factor=0.88,
        role="overprovisioned",
    ),
    # NAT Gateways (1)
    ResourceSpec(
        service="NAT Gateways",
        resource_id="nat-egress-prod-us-east-1",
        instance_type="nat-gateway-regional",
        region="us-east-1",
        base_hourly_cost_usd=1.12,
        base_cpu_pct=36.0,
        base_mem_pct=30.0,
        diurnal_cost_amp=0.22,
        diurnal_util_amp=14.0,
        weekend_factor=0.68,
        role="nat_egress",
    ),
)


def _diurnal_multiplier(dt: datetime, weekend_factor: float) -> float:
    """Smooth diurnal curve peaking at ~15:00 UTC and dipping at ~04:00 UTC."""
    hour_angle = 2.0 * math.pi * (dt.hour - 9) / 24.0
    wave = math.sin(hour_angle)  # [-1, +1]
    day_factor = 1.0 if dt.weekday() < 5 else weekend_factor
    return day_factor * (1.0 + 0.25 * wave)


def _clipped_noise(rng: np.random.Generator, scale: float, max_sigma: float = 2.2) -> float:
    """Return bounded relative Gaussian perturbation centered at 0."""
    if scale <= 0.0:
        return 0.0
    z = float(np.clip(rng.normal(0.0, 1.0), -max_sigma, max_sigma))
    return z * scale


def generate_telemetry(
    preset: str = "enterprise_saas",
    hours: int = HOURS_PER_MONTH,
    seed: int = 42,
) -> list[TelemetryRecord]:
    """Generate deterministic multi-cloud CUR telemetry for a FinOps scenario.

    Args:
        preset: One of ``enterprise_saas``, ``runaway_spike``, or ``ml_training_cluster``.
        hours: Number of hourly intervals to simulate (default 720 = 30 days).
        seed: Random seed for reproducible noise generation.

    Returns:
        Chronologically ordered list of ``TelemetryRecord`` entries (``hours * 12`` rows).
    """
    if preset not in SCENARIO_PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Expected one of: {', '.join(SCENARIO_PRESETS)}"
        )
    if hours <= 0:
        raise ValueError(f"hours must be a positive integer, got {hours}")

    rng = np.random.default_rng(seed)
    n_fleet = len(PRODUCTION_FLEET)
    # Pre-generate bounded normal perturbations in bulk for sub-15ms execution
    noise = np.clip(rng.normal(0.0, 1.0, size=(hours, n_fleet, 3)), -2.2, 2.2)
    noise_list = noise.tolist()

    records: list[TelemetryRecord] = []
    spike_start_hour = max(0, hours - RUNAWAY_SPIKE_WINDOW_HOURS)

    for h in range(hours):
        dt = BASE_START_UTC + timedelta(hours=h)
        ts_iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        weekday = dt.weekday()
        hour_of_day = dt.hour
        wave = math.sin(2.0 * math.pi * (hour_of_day - 9) / 24.0)
        in_training_burst = 10 <= hour_of_day <= 15
        is_spike_window = preset == "runaway_spike" and h >= spike_start_hour
        h_noise = noise_list[h]

        for idx, spec in enumerate(PRODUCTION_FLEET):
            day_factor = 1.0 if weekday < 5 else spec.weekend_factor
            diurnal = day_factor * (1.0 + 0.25 * wave)

            if spec.diurnal_cost_amp == 0.0:
                cost = spec.base_hourly_cost_usd
            else:
                cost = spec.base_hourly_cost_usd * (
                    day_factor * (1.0 + spec.diurnal_cost_amp * wave)
                )

            cpu = spec.base_cpu_pct * day_factor + spec.diurnal_util_amp * wave
            mem = spec.base_mem_pct * (0.9 + 0.1 * day_factor) + (spec.diurnal_util_amp * 0.45) * wave

            if preset == "ml_training_cluster":
                if spec.role in ("gpu_batch", "steady") and spec.service in (
                    "Compute VMs",
                    "Kubernetes Node Pools",
                ):
                    if in_training_burst:
                        cost *= 1.85
                        cpu = max(cpu, 84.0) + 6.0 * diurnal * 0.1
                        mem = max(mem, 76.0)
                    else:
                        cost *= 0.65
                        cpu = min(cpu, 18.0)
                        mem = min(mem, 24.0)

            n_cost, n_cpu, n_mem = h_noise[idx]
            cost *= 1.0 + n_cost * 0.012
            cpu += n_cpu * 1.8
            mem += n_mem * 1.5

            if is_spike_window:
                if spec.resource_id == RUNAWAY_PRIMARY_RESOURCE_ID:
                    cost *= RUNAWAY_SPIKE_MULTIPLIER
                    cpu = 91.0 + n_cpu * 2.0
                    mem = 82.0 + n_mem * 2.0
                elif spec.resource_id == RUNAWAY_SECONDARY_RESOURCE_ID:
                    cost *= RUNAWAY_SPIKE_MULTIPLIER
                    cpu = 96.0 + n_cpu * 1.5
                    mem = 89.0 + n_mem * 1.5

            cpu = min(99.8, max(0.2, cpu))
            mem = min(99.5, max(0.5, mem))
            if cost < 0.001:
                cost = 0.001

            records.append(
                TelemetryRecord(
                    timestamp=ts_iso,
                    service=spec.service,
                    resource_id=spec.resource_id,
                    instance_type=spec.instance_type,
                    region=spec.region,
                    cpu_pct=round(cpu, 2),
                    mem_pct=round(mem, 2),
                    hourly_cost_usd=round(cost, 4),
                )
            )

    return records


def _parse_iso_timestamp(raw: str, row_num: int) -> str:
    """Validate and normalize an ISO-8601 timestamp string to UTC ISO format."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"Row {row_num}: 'timestamp' must not be empty.")
    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_num}: invalid ISO-8601 timestamp '{raw}'."
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_finite_float(
    raw: str,
    field: str,
    row_num: int,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    """Parse a finite float within optional inclusive bounds."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"Row {row_num}: '{field}' must not be empty.")
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_num}: '{field}' must be numeric, got '{raw}'."
        ) from exc
    if not math.isfinite(val):
        raise ValueError(f"Row {row_num}: '{field}' must be finite, got '{raw}'.")
    if min_val is not None and val < min_val:
        raise ValueError(
            f"Row {row_num}: '{field}' must be >= {min_val}, got {val}."
        )
    if max_val is not None and val > max_val:
        raise ValueError(
            f"Row {row_num}: '{field}' must be <= {max_val}, got {val}."
        )
    return val


def parse_cur_csv(csv_text: str) -> list[TelemetryRecord]:
    """Parse and validate a custom Cloud Cost & Usage Report (CUR) CSV payload.

    Expected columns:
        ``timestamp,service,resource_id,instance_type,region,cpu_pct,mem_pct,hourly_cost_usd``

    Raises:
        ValueError: When headers are missing/invalid, rows are malformed, or values
            fail type or range validation.
    """
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("CSV input is empty.")

    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if reader.fieldnames is None:
        raise ValueError("CSV header row is missing.")

    normalized_headers = [h.strip() if h is not None else "" for h in reader.fieldnames]
    if any(h == "" for h in normalized_headers):
        raise ValueError("CSV header contains empty column name(s).")
    if len(set(normalized_headers)) != len(normalized_headers):
        raise ValueError("CSV header contains duplicate column name(s).")

    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in normalized_headers]
    if missing:
        raise ValueError(
            f"CSV missing required column(s): {', '.join(missing)}. "
            f"Required: {', '.join(REQUIRED_CSV_COLUMNS)}"
        )

    reader.fieldnames = normalized_headers
    records: list[TelemetryRecord] = []

    for row_num, row in enumerate(reader, start=2):
        # DictReader sets None key for extra columns and None values for missing columns
        if None in row:
            raise ValueError(
                f"Row {row_num}: unexpected extra column(s) in CSV row."
            )
        missing_cells = [col for col in REQUIRED_CSV_COLUMNS if row.get(col) is None]
        if missing_cells:
            raise ValueError(
                f"Row {row_num}: missing value(s) for column(s): {', '.join(missing_cells)}."
            )

        timestamp = _parse_iso_timestamp(row["timestamp"], row_num)
        service = row["service"].strip()
        resource_id = row["resource_id"].strip()
        instance_type = row["instance_type"].strip()
        region = row["region"].strip()

        for col_name, col_val in (
            ("service", service),
            ("resource_id", resource_id),
            ("instance_type", instance_type),
            ("region", region),
        ):
            if not col_val:
                raise ValueError(f"Row {row_num}: '{col_name}' must not be empty.")

        cpu_pct = _parse_finite_float(row["cpu_pct"], "cpu_pct", row_num, 0.0, 100.0)
        mem_pct = _parse_finite_float(row["mem_pct"], "mem_pct", row_num, 0.0, 100.0)
        hourly_cost_usd = _parse_finite_float(
            row["hourly_cost_usd"], "hourly_cost_usd", row_num, 0.0, None
        )

        records.append(
            TelemetryRecord(
                timestamp=timestamp,
                service=service,
                resource_id=resource_id,
                instance_type=instance_type,
                region=region,
                cpu_pct=round(cpu_pct, 2),
                mem_pct=round(mem_pct, 2),
                hourly_cost_usd=round(hourly_cost_usd, 4),
            )
        )

    if not records:
        raise ValueError("CSV contains a valid header but no telemetry data rows.")

    records.sort(key=lambda r: (r.timestamp, r.resource_id))
    return records


def records_to_csv(records: Iterable[TelemetryRecord]) -> str:
    """Serialize ``TelemetryRecord`` items to a standard CUR CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(REQUIRED_CSV_COLUMNS)
    for rec in records:
        writer.writerow(
            [
                rec.timestamp,
                rec.service,
                rec.resource_id,
                rec.instance_type,
                rec.region,
                rec.cpu_pct,
                rec.mem_pct,
                rec.hourly_cost_usd,
            ]
        )
    return buf.getvalue()
