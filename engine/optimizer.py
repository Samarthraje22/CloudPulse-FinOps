"""Resource right-sizing, zombie detection, and commitment optimization engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from engine.telemetry import HOURS_PER_MONTH, TelemetryRecord


@dataclass(frozen=True)
class InstanceCatalogSpec:
    """Enterprise cloud instance / service tier pricing specification."""

    instance_type: str
    service: str
    vcpu: int
    memory_gb: float
    hourly_usd: float
    next_smaller_tier: str | None = None
    downsize_ratio: float = 0.5  # Optimized cost / current cost when downsized


INSTANCE_CATALOG: dict[str, InstanceCatalogSpec] = {
    # General-purpose / Compute VMs
    "t3.medium": InstanceCatalogSpec("t3.medium", "Compute VMs", 2, 4.0, 0.0416, None, 1.0),
    "t3.large": InstanceCatalogSpec("t3.large", "Compute VMs", 2, 8.0, 0.0832, "t3.medium", 0.50),
    "t3.xlarge": InstanceCatalogSpec("t3.xlarge", "Compute VMs", 4, 16.0, 0.1664, "t3.large", 0.50),
    "m5.large": InstanceCatalogSpec("m5.large", "Compute VMs", 2, 8.0, 0.096, "t3.medium", 0.43),
    "m5.xlarge": InstanceCatalogSpec("m5.xlarge", "Compute VMs", 4, 16.0, 0.192, "m5.large", 0.50),
    "m5.2xlarge": InstanceCatalogSpec("m5.2xlarge", "Compute VMs", 8, 32.0, 0.384, "m5.xlarge", 0.50),
    "m6i.large": InstanceCatalogSpec("m6i.large", "Compute VMs", 2, 8.0, 0.096, "t3.medium", 0.43),
    "m6i.xlarge": InstanceCatalogSpec("m6i.xlarge", "Compute VMs", 4, 16.0, 0.192, "m6i.large", 0.50),
    "m6i.2xlarge": InstanceCatalogSpec("m6i.2xlarge", "Compute VMs", 8, 32.0, 0.384, "m6i.xlarge", 0.50),
    "m6i.4xlarge": InstanceCatalogSpec("m6i.4xlarge", "Compute VMs", 16, 64.0, 0.768, "m6i.2xlarge", 0.50),
    "c6i.large": InstanceCatalogSpec("c6i.large", "Compute VMs", 2, 4.0, 0.085, None, 1.0),
    "c6i.xlarge": InstanceCatalogSpec("c6i.xlarge", "Compute VMs", 4, 8.0, 0.170, "c6i.large", 0.50),
    "c6i.2xlarge": InstanceCatalogSpec("c6i.2xlarge", "Compute VMs", 8, 16.0, 0.340, "c6i.xlarge", 0.50),
    "c6i.4xlarge": InstanceCatalogSpec("c6i.4xlarge", "Compute VMs", 16, 32.0, 0.680, "c6i.2xlarge", 0.50),
    # GPU instances
    "g5.xlarge": InstanceCatalogSpec("g5.xlarge", "Compute VMs", 4, 16.0, 1.006, None, 1.0),
    "g5.2xlarge": InstanceCatalogSpec("g5.2xlarge", "Compute VMs", 8, 32.0, 1.212, "g5.xlarge", 0.83),
    "g5.4xlarge": InstanceCatalogSpec("g5.4xlarge", "Compute VMs", 16, 64.0, 1.624, "g5.2xlarge", 0.75),
    # Managed PostgreSQL
    "db.r6g.large": InstanceCatalogSpec("db.r6g.large", "Managed PostgreSQL", 2, 16.0, 0.260, None, 1.0),
    "db.r6g.xlarge": InstanceCatalogSpec("db.r6g.xlarge", "Managed PostgreSQL", 4, 32.0, 0.520, "db.r6g.large", 0.50),
    "db.r6g.2xlarge": InstanceCatalogSpec("db.r6g.2xlarge", "Managed PostgreSQL", 8, 64.0, 1.040, "db.r6g.xlarge", 0.50),
    "db.r6g.4xlarge": InstanceCatalogSpec("db.r6g.4xlarge", "Managed PostgreSQL", 16, 128.0, 2.080, "db.r6g.2xlarge", 0.50),
    "db.m6i.large": InstanceCatalogSpec("db.m6i.large", "Managed PostgreSQL", 2, 8.0, 0.178, None, 1.0),
    "db.m6i.xlarge": InstanceCatalogSpec("db.m6i.xlarge", "Managed PostgreSQL", 4, 16.0, 0.355, "db.m6i.large", 0.50),
    "db.m6i.2xlarge": InstanceCatalogSpec("db.m6i.2xlarge", "Managed PostgreSQL", 8, 32.0, 0.710, "db.m6i.xlarge", 0.50),
    # Kubernetes node pools
    "n2-standard-4": InstanceCatalogSpec("n2-standard-4", "Kubernetes Node Pools", 4, 16.0, 0.194, None, 1.0),
    "n2-standard-8": InstanceCatalogSpec("n2-standard-8", "Kubernetes Node Pools", 8, 32.0, 0.775, "n2-standard-4", 0.50),
    "n2-standard-16": InstanceCatalogSpec("n2-standard-16", "Kubernetes Node Pools", 16, 64.0, 1.550, "n2-standard-8", 0.50),
    # Storage & Networking tiers
    "s3-standard-ia": InstanceCatalogSpec("s3-standard-ia", "Object Storage", 0, 0.0, 0.460, "s3-glacier-instant", 0.58),
    "gcs-multi-regional": InstanceCatalogSpec("gcs-multi-regional", "Object Storage", 0, 0.0, 0.920, "gcs-regional-nearline", 0.50),
    "nat-gateway-regional": InstanceCatalogSpec("nat-gateway-regional", "NAT Gateways", 0, 0.0, 1.120, None, 1.0),
}


@dataclass(frozen=True)
class OptimizationRecommendation:
    """Actionable FinOps right-sizing, zombie cleanup, or commitment shift item."""

    rec_id: str
    resource_id: str
    service: str
    region: str
    category: str  # "terminate_zombie" | "downsize" | "commitment_ri" | "commitment_spot"
    title: str
    current_instance_type: str
    recommended_instance_type: str
    p95_cpu_pct: float
    p95_mem_pct: float
    avg_cpu_pct: float
    avg_mem_pct: float
    current_hourly_usd: float
    optimized_hourly_usd: float
    monthly_savings_usd: float
    annual_savings_usd: float
    savings_pct: float
    sla_risk_penalty: float
    confidence: str
    rationale: str
    priority_rank: int

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


@dataclass(frozen=True)
class HourlyOptimizationPoint:
    """Single hourly point comparing baseline/actual spend vs simulated optimized spend."""

    timestamp: str
    actual_usd: float
    optimized_usd: float

    def to_dict(self) -> dict[str, str | float]:
        return {
            "timestamp": self.timestamp,
            "actual_usd": self.actual_usd,
            "optimized_usd": self.optimized_usd,
        }


@dataclass(frozen=True)
class OptimizationSimulation:
    """Complete optimization recommendation set and simulated financial KPIs."""

    current_monthly_run_rate_usd: float
    optimized_monthly_run_rate_usd: float
    monthly_savings_usd: float
    annual_savings_usd: float
    savings_pct: float
    sla_headroom_score: float
    selected_rec_ids: list[str]
    recommendations: list[OptimizationRecommendation]
    hourly_curve: list[HourlyOptimizationPoint]

    def to_dict(self) -> dict[str, object]:
        return {
            "current_monthly_run_rate_usd": self.current_monthly_run_rate_usd,
            "optimized_monthly_run_rate_usd": self.optimized_monthly_run_rate_usd,
            "monthly_savings_usd": self.monthly_savings_usd,
            "annual_savings_usd": self.annual_savings_usd,
            "savings_pct": self.savings_pct,
            "sla_headroom_score": self.sla_headroom_score,
            "selected_rec_ids": self.selected_rec_ids,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "hourly_curve": [p.to_dict() for p in self.hourly_curve],
        }


def _compute_resource_recommendations(
    records: Sequence[TelemetryRecord],
) -> tuple[list[OptimizationRecommendation], dict[str, float]]:
    """Analyze p95 utilization & cost stability per resource to build ranked recommendations.

    Returns:
        Tuple of ``(sorted_recommendations, baseline_hourly_cost_by_resource)``.
    """
    by_resource: dict[str, list[TelemetryRecord]] = defaultdict(list)
    for rec in records:
        by_resource[rec.resource_id].append(rec)

    raw_recs: list[OptimizationRecommendation] = []
    baseline_hourly_by_res: dict[str, float] = {}

    for resource_id, res_recs in sorted(by_resource.items()):
        res_sorted = sorted(res_recs, key=lambda r: r.timestamp)
        sample = res_sorted[0]
        n_hours = len(res_sorted)

        cpus = np.array([r.cpu_pct for r in res_sorted], dtype=np.float64)
        mems = np.array([r.mem_pct for r in res_sorted], dtype=np.float64)
        costs = np.array([r.hourly_cost_usd for r in res_sorted], dtype=np.float64)

        p95_cpu = float(np.percentile(cpus, 95))
        p95_mem = float(np.percentile(mems, 95))
        avg_cpu = float(np.mean(cpus))
        avg_mem = float(np.mean(mems))
        # Use median hourly cost as steady run-rate (resistant to transient 36h spikes)
        median_cost = float(np.median(costs))
        mean_cost = float(np.mean(costs))
        baseline_hourly_by_res[resource_id] = mean_cost

        std_cost = float(np.std(costs))
        cv_cost = std_cost / max(mean_cost, 1e-6)
        cv_cpu = float(np.std(cpus)) / max(avg_cpu, 1e-6)

        catalog_spec = INSTANCE_CATALOG.get(sample.instance_type)

        # 1. Zombie Resource Termination: < 3% avg utilization for 7+ days (168+ hours)
        #    (or across full span if custom CSV is shorter than 7 days)
        zombie_hours = int(np.sum(cpus < 5.0))
        if (
            zombie_hours >= min(168, n_hours)
            and avg_cpu < 3.0
            and p95_cpu < 6.0
            and p95_mem < 15.0
        ):
            optimized_hr = 0.0
            monthly_sav = median_cost * HOURS_PER_MONTH
            raw_recs.append(
                OptimizationRecommendation(
                    rec_id=f"rec-zombie-{resource_id}",
                    resource_id=resource_id,
                    service=sample.service,
                    region=sample.region,
                    category="terminate_zombie",
                    title=f"Decommission idle {sample.service} resource",
                    current_instance_type=sample.instance_type,
                    recommended_instance_type="Decommission / Terminate",
                    p95_cpu_pct=round(p95_cpu, 2),
                    p95_mem_pct=round(p95_mem, 2),
                    avg_cpu_pct=round(avg_cpu, 2),
                    avg_mem_pct=round(avg_mem, 2),
                    current_hourly_usd=round(median_cost, 4),
                    optimized_hourly_usd=0.0,
                    monthly_savings_usd=round(monthly_sav, 2),
                    annual_savings_usd=round(monthly_sav * 12.0, 2),
                    savings_pct=100.0,
                    sla_risk_penalty=0.5,
                    confidence="high",
                    rationale=(
                        f"Utilization stayed below 3% (p95 CPU {p95_cpu:.1f}%, "
                        f"p95 Mem {p95_mem:.1f}%) across {zombie_hours}h; safe to snapshot and terminate."
                    ),
                    priority_rank=0,
                )
            )
            continue

        # 2. Instance / Tier Downsizing: p95 CPU < 25% and p95 Memory < 35%
        #    For Object Storage, only downsize multi-regional / standard hot tiers
        #    (already-tiered IA storage is excluded from CPU/Mem-based downsizing).
        storage_tier_eligible = (
            sample.service != "Object Storage"
            or "multi-regional" in sample.instance_type
            or sample.instance_type.endswith("-standard")
        )
        if storage_tier_eligible and p95_cpu < 25.0 and p95_mem < 35.0:
            if catalog_spec and catalog_spec.next_smaller_tier:
                target_tier = catalog_spec.next_smaller_tier
                ratio = catalog_spec.downsize_ratio
            else:
                target_tier = f"{sample.instance_type} (50% right-sized)"
                ratio = 0.50

            optimized_hr = median_cost * ratio
            monthly_sav = (median_cost - optimized_hr) * HOURS_PER_MONTH
            sav_pct = (1.0 - ratio) * 100.0
            # Headroom penalty scales slightly if p95 is closer to 25%/35%
            risk_penalty = round(1.5 + (p95_cpu / 25.0) * 1.5, 2)

            raw_recs.append(
                OptimizationRecommendation(
                    rec_id=f"rec-downsize-{resource_id}",
                    resource_id=resource_id,
                    service=sample.service,
                    region=sample.region,
                    category="downsize",
                    title=f"Downsize {sample.instance_type} → {target_tier}",
                    current_instance_type=sample.instance_type,
                    recommended_instance_type=target_tier,
                    p95_cpu_pct=round(p95_cpu, 2),
                    p95_mem_pct=round(p95_mem, 2),
                    avg_cpu_pct=round(avg_cpu, 2),
                    avg_mem_pct=round(avg_mem, 2),
                    current_hourly_usd=round(median_cost, 4),
                    optimized_hourly_usd=round(optimized_hr, 4),
                    monthly_savings_usd=round(monthly_sav, 2),
                    annual_savings_usd=round(monthly_sav * 12.0, 2),
                    savings_pct=round(sav_pct, 1),
                    sla_risk_penalty=risk_penalty,
                    confidence="high",
                    rationale=(
                        f"p95 CPU ({p95_cpu:.1f}%) and p95 Memory ({p95_mem:.1f}%) "
                        f"leave >65% unused capacity; downsizing preserves >=50% headroom."
                    ),
                    priority_rank=0,
                )
            )
            continue

        # 3. Commitment Shift (1-Year Reserved vs. Spot) on compute/DB/K8s workloads
        if sample.service in ("Compute VMs", "Managed PostgreSQL", "Kubernetes Node Pools"):
            # 3a. Bursty batch / GPU workload -> Spot commitment shift (58%-62% savings)
            if cv_cpu >= 0.40 and p95_cpu >= 75.0 and sample.service != "Managed PostgreSQL":
                spot_discount = 0.60 if sample.service == "Compute VMs" else 0.58
                optimized_hr = median_cost * (1.0 - spot_discount)
                monthly_sav = (median_cost - optimized_hr) * HOURS_PER_MONTH
                raw_recs.append(
                    OptimizationRecommendation(
                        rec_id=f"rec-spot-{resource_id}",
                        resource_id=resource_id,
                        service=sample.service,
                        region=sample.region,
                        category="commitment_spot",
                        title=f"Shift burst batch {sample.instance_type} to Spot Fleet",
                        current_instance_type=sample.instance_type,
                        recommended_instance_type=f"{sample.instance_type} (Spot)",
                        p95_cpu_pct=round(p95_cpu, 2),
                        p95_mem_pct=round(p95_mem, 2),
                        avg_cpu_pct=round(avg_cpu, 2),
                        avg_mem_pct=round(avg_mem, 2),
                        current_hourly_usd=round(median_cost, 4),
                        optimized_hourly_usd=round(optimized_hr, 4),
                        monthly_savings_usd=round(monthly_sav, 2),
                        annual_savings_usd=round(monthly_sav * 12.0, 2),
                        savings_pct=round(spot_discount * 100.0, 1),
                        sla_risk_penalty=5.5,
                        confidence="medium",
                        rationale=(
                            f"Bursty batch profile (CPU CV {cv_cpu:.2f}, p95 CPU {p95_cpu:.1f}%) "
                            f"is interrupt-tolerant; Spot pools deliver {spot_discount * 100:.0f}% unit-cost reduction."
                        ),
                        priority_rank=0,
                    )
                )
            # 3b. Steady 24/7 baseline workload (low cost variance) -> 1-Year Reserved (38%-42%)
            elif cv_cost < 0.05 and avg_cpu >= 30.0:
                ri_discount = 0.40 if sample.service == "Managed PostgreSQL" else 0.38
                optimized_hr = median_cost * (1.0 - ri_discount)
                monthly_sav = (median_cost - optimized_hr) * HOURS_PER_MONTH
                raw_recs.append(
                    OptimizationRecommendation(
                        rec_id=f"rec-ri-{resource_id}",
                        resource_id=resource_id,
                        service=sample.service,
                        region=sample.region,
                        category="commitment_ri",
                        title=f"Convert {sample.instance_type} to 1-Yr Reserved",
                        current_instance_type=sample.instance_type,
                        recommended_instance_type=f"{sample.instance_type} (1-Yr RI)",
                        p95_cpu_pct=round(p95_cpu, 2),
                        p95_mem_pct=round(p95_mem, 2),
                        avg_cpu_pct=round(avg_cpu, 2),
                        avg_mem_pct=round(avg_mem, 2),
                        current_hourly_usd=round(median_cost, 4),
                        optimized_hourly_usd=round(optimized_hr, 4),
                        monthly_savings_usd=round(monthly_sav, 2),
                        annual_savings_usd=round(monthly_sav * 12.0, 2),
                        savings_pct=round(ri_discount * 100.0, 1),
                        sla_risk_penalty=0.5,
                        confidence="high",
                        rationale=(
                            f"Steady 24/7 baseline (hourly cost CV {cv_cost:.3f}, avg CPU {avg_cpu:.1f}%) "
                            f"qualifies for 1-Year No-Upfront Reserved commitment ({ri_discount * 100:.0f}% savings)."
                        ),
                        priority_rank=0,
                    )
                )

    raw_recs.sort(key=lambda r: (-r.monthly_savings_usd, r.resource_id))
    ranked_recs = [
        OptimizationRecommendation(
            rec_id=r.rec_id,
            resource_id=r.resource_id,
            service=r.service,
            region=r.region,
            category=r.category,
            title=r.title,
            current_instance_type=r.current_instance_type,
            recommended_instance_type=r.recommended_instance_type,
            p95_cpu_pct=r.p95_cpu_pct,
            p95_mem_pct=r.p95_mem_pct,
            avg_cpu_pct=r.avg_cpu_pct,
            avg_mem_pct=r.avg_mem_pct,
            current_hourly_usd=r.current_hourly_usd,
            optimized_hourly_usd=r.optimized_hourly_usd,
            monthly_savings_usd=r.monthly_savings_usd,
            annual_savings_usd=r.annual_savings_usd,
            savings_pct=r.savings_pct,
            sla_risk_penalty=r.sla_risk_penalty,
            confidence=r.confidence,
            rationale=r.rationale,
            priority_rank=idx,
        )
        for idx, r in enumerate(raw_recs, start=1)
    ]
    return ranked_recs, baseline_hourly_by_res


def simulate_optimizations(
    records: Sequence[TelemetryRecord],
    selected_rec_ids: Sequence[str] | None = None,
) -> OptimizationSimulation:
    """Simulate applying a subset (or all) of right-sizing & commitment recommendations.

    Args:
        records: Chronological or unsorted CUR telemetry records.
        selected_rec_ids: Recommendation IDs to activate. Pass ``None`` to apply all
            recommendations, or ``[]`` to simulate zero active optimizations.
    """
    if not records:
        raise ValueError("Cannot optimize empty telemetry records.")

    recommendations, _ = _compute_resource_recommendations(records)
    valid_ids = {r.rec_id for r in recommendations}

    if selected_rec_ids is None:
        active_ids = [r.rec_id for r in recommendations]
    else:
        seen: set[str] = set()
        active_ids = []
        for rid in selected_rec_ids:
            if rid in valid_ids and rid not in seen:
                seen.add(rid)
                active_ids.append(rid)

    active_set = set(active_ids)

    # Map resource_id -> cost scaling ratio for active recommendations
    cost_ratio_by_res: dict[str, float] = {}
    total_penalty = 0.0
    for rec in recommendations:
        if rec.rec_id in active_set:
            ratio = (
                rec.optimized_hourly_usd / max(rec.current_hourly_usd, 1e-6)
                if rec.current_hourly_usd > 0
                else 1.0
            )
            cost_ratio_by_res[rec.resource_id] = max(0.0, min(1.0, ratio))
            total_penalty += rec.sla_risk_penalty

    # Build hourly curve comparing actual vs simulated optimized spend
    hourly_actual: dict[str, float] = defaultdict(float)
    hourly_opt: dict[str, float] = defaultdict(float)

    for rec in records:
        cost = rec.hourly_cost_usd
        hourly_actual[rec.timestamp] += cost
        hourly_opt[rec.timestamp] += cost * cost_ratio_by_res.get(rec.resource_id, 1.0)

    sorted_ts = sorted(hourly_actual.keys())
    n_hours = len(sorted_ts)
    scale_to_month = HOURS_PER_MONTH / max(n_hours, 1)

    total_actual_window = sum(hourly_actual[ts] for ts in sorted_ts)
    total_opt_window = sum(hourly_opt[ts] for ts in sorted_ts)

    current_monthly = total_actual_window * scale_to_month
    optimized_monthly = total_opt_window * scale_to_month
    monthly_savings = max(0.0, current_monthly - optimized_monthly)
    annual_savings = monthly_savings * 12.0
    savings_pct = (
        (monthly_savings / current_monthly) * 100.0 if current_monthly > 0.0 else 0.0
    )

    sla_headroom = max(0.0, min(100.0, 100.0 - total_penalty))

    hourly_curve = [
        HourlyOptimizationPoint(
            timestamp=ts,
            actual_usd=round(hourly_actual[ts], 4),
            optimized_usd=round(hourly_opt[ts], 4),
        )
        for ts in sorted_ts
    ]

    return OptimizationSimulation(
        current_monthly_run_rate_usd=round(current_monthly, 2),
        optimized_monthly_run_rate_usd=round(optimized_monthly, 2),
        monthly_savings_usd=round(monthly_savings, 2),
        annual_savings_usd=round(annual_savings, 2),
        savings_pct=round(savings_pct, 2),
        sla_headroom_score=round(sla_headroom, 1),
        selected_rec_ids=active_ids,
        recommendations=recommendations,
        hourly_curve=hourly_curve,
    )
