"""Pure-NumPy seasonal spend decomposition, MAD anomaly detection, and 30-day forecasting."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np

from engine.telemetry import TelemetryRecord

HOURS_PER_WEEK = 168
DEFAULT_MODIFIED_Z_THRESHOLD = 3.5
MAD_CONSISTENCY_FACTOR = 0.6745
ROBUST_SIGMA_FACTOR = 1.4826  # 1 / 0.6745


@dataclass(frozen=True)
class AnomalyEvent:
    """Detected spend anomaly isolated to a specific cloud resource and time window."""

    resource_id: str
    service: str
    instance_type: str
    region: str
    start_timestamp: str
    end_timestamp: str
    duration_hours: int
    baseline_hourly_usd: float
    peak_hourly_usd: float
    excess_hourly_usd: float
    excess_total_usd: float
    peak_multiplier: float
    max_modified_z: float
    severity: str
    root_cause_summary: str

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


@dataclass(frozen=True)
class AggregateAnomalyWindow:
    """Fleet-wide billing anomaly window cross-referenced to offending resources."""

    start_timestamp: str
    end_timestamp: str
    duration_hours: int
    primary_resource_id: str
    offending_resource_ids: list[str]
    baseline_hourly_usd: float
    peak_hourly_usd: float
    excess_hourly_usd: float
    excess_total_usd: float
    peak_multiplier: float
    max_modified_z: float
    severity: str
    root_cause_summary: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class HourlySpendPoint:
    """Single hourly point in the decomposed aggregate spend series."""

    timestamp: str
    actual_usd: float
    baseline_usd: float
    residual_usd: float
    modified_z: float
    is_anomaly: bool

    def to_dict(self) -> dict[str, str | float | bool]:
        return {
            "timestamp": self.timestamp,
            "actual_usd": self.actual_usd,
            "baseline_usd": self.baseline_usd,
            "residual_usd": self.residual_usd,
            "modified_z": self.modified_z,
            "is_anomaly": self.is_anomaly,
        }


@dataclass(frozen=True)
class ForecastPoint:
    """Daily spend projection with 95% confidence bounds."""

    date: str
    day_index: int
    projected_usd: float
    lower_95_usd: float
    upper_95_usd: float

    def to_dict(self) -> dict[str, str | int | float]:
        return {
            "date": self.date,
            "day_index": self.day_index,
            "projected_usd": self.projected_usd,
            "lower_95_usd": self.lower_95_usd,
            "upper_95_usd": self.upper_95_usd,
        }


@dataclass(frozen=True)
class ForecastSummary:
    """30-day forward spend projection summary."""

    horizon_days: int
    projected_total_usd: float
    lower_95_total_usd: float
    upper_95_total_usd: float
    daily_points: list[ForecastPoint]

    def to_dict(self) -> dict[str, object]:
        return {
            "horizon_days": self.horizon_days,
            "projected_total_usd": self.projected_total_usd,
            "lower_95_total_usd": self.lower_95_total_usd,
            "upper_95_total_usd": self.upper_95_total_usd,
            "daily_points": [p.to_dict() for p in self.daily_points],
        }


@dataclass(frozen=True)
class AnomalyAnalysis:
    """Complete seasonal decomposition, anomaly isolation, and forecast output."""

    total_actual_spend_usd: float
    total_baseline_spend_usd: float
    total_excess_spend_usd: float
    threshold_modified_z: float
    seasonal_profile_168h: list[float]
    anomalies: list[AnomalyEvent]
    critical_anomalies: list[AnomalyEvent]
    aggregate_anomalies: list[AggregateAnomalyWindow]
    hourly_series: list[HourlySpendPoint]
    forecast: ForecastSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "total_actual_spend_usd": self.total_actual_spend_usd,
            "total_baseline_spend_usd": self.total_baseline_spend_usd,
            "total_excess_spend_usd": self.total_excess_spend_usd,
            "threshold_modified_z": self.threshold_modified_z,
            "seasonal_profile_168h": self.seasonal_profile_168h,
            "anomalies": [a.to_dict() for a in self.anomalies],
            "critical_anomalies": [a.to_dict() for a in self.critical_anomalies],
            "aggregate_anomalies": [w.to_dict() for w in self.aggregate_anomalies],
            "hourly_series": [h.to_dict() for h in self.hourly_series],
            "forecast": self.forecast.to_dict(),
        }


def _parse_utc(ts: str) -> datetime:
    normalized = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    dt = datetime.fromisoformat(normalized)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _compute_168h_seasonal_baseline(
    hours_of_week: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a robust 168-hour seasonal profile using bucket medians.

    Using medians prevents transient billing spikes in the final hours from
    corrupting the baseline profile of the same hour-of-week.
    """
    global_median = float(np.median(values))
    how_list = hours_of_week.tolist()
    val_list = values.tolist()

    buckets: list[list[float]] = [[] for _ in range(HOURS_PER_WEEK)]
    hod_buckets: list[list[float]] = [[] for _ in range(24)]
    for slot, val in zip(how_list, val_list):
        buckets[slot].append(val)
        hod_buckets[slot % 24].append(val)

    hod_profile = [
        statistics.median(b) if b else global_median for b in hod_buckets
    ]
    profile_168h = np.array(
        [
            statistics.median(buckets[slot]) if buckets[slot] else hod_profile[slot % 24]
            for slot in range(HOURS_PER_WEEK)
        ],
        dtype=np.float64,
    )

    baseline_series = profile_168h[hours_of_week]
    return profile_168h, baseline_series


MIN_RELATIVE_SCALE = 0.015  # 1.5% relative noise floor prevents tiny jitter blips from inflating Z
MIN_SURGE_MULTIPLIER = 1.15  # Require at least +15% above seasonal baseline to flag spend surge


def _compute_modified_z_scores(
    actual: np.ndarray,
    baseline: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute Iglewicz-Hoaglin Modified Z-Scores on relative seasonal residuals.

    Normalizing residuals by ``baseline`` eliminates diurnal heteroscedasticity
    (e.g., normal peak-hour variance looking inflated relative to off-peak variance).
    """
    rel_residuals = (actual - baseline) / np.maximum(baseline, 1e-6)
    med_r = float(np.median(rel_residuals))
    centered = rel_residuals - med_r
    abs_dev = np.abs(centered)
    mad = float(np.median(abs_dev))

    if mad > 1e-9:
        scale = max(mad, MIN_RELATIVE_SCALE)
        z_scores = MAD_CONSISTENCY_FACTOR * centered / scale
        return z_scores, scale

    # Standard fallback when >50% of residuals equal median (e.g. flat-rate resource)
    mean_ad = float(np.mean(abs_dev))
    if mean_ad > 1e-9:
        scale = max(1.253314 * mean_ad, MIN_RELATIVE_SCALE)
        z_scores = MAD_CONSISTENCY_FACTOR * centered / scale
        return z_scores, scale

    return np.zeros_like(rel_residuals, dtype=np.float64), 0.0


def _group_anomaly_indices(indices: Sequence[int], max_gap: int = 1) -> list[list[int]]:
    """Group sorted anomalous hour indices into contiguous event windows."""
    if not indices:
        return []
    windows: list[list[int]] = [[indices[0]]]
    for idx in indices[1:]:
        if idx - windows[-1][-1] <= max_gap + 1:
            windows[-1].append(idx)
        else:
            windows.append([idx])
    return windows


def _classify_severity(
    duration_hours: int,
    max_modified_z: float,
    peak_multiplier: float,
    excess_total_usd: float,
) -> str:
    if (
        duration_hours >= 2
        or max_modified_z >= 6.0
        or (peak_multiplier >= 2.5 and excess_total_usd >= 5.0)
    ):
        return "critical"
    return "warning"


def _build_root_cause_summary(
    resource_id: str,
    service: str,
    region: str,
    duration_hours: int,
    peak_multiplier: float,
    excess_total_usd: float,
    excess_hourly_usd: float,
    avg_cpu_window: float,
    avg_cpu_baseline: float,
) -> str:
    if avg_cpu_window > max(70.0, avg_cpu_baseline * 1.4):
        util_note = (
            f"concurrent CPU saturation ({avg_cpu_window:.1f}% vs "
            f"{avg_cpu_baseline:.1f}% baseline)"
        )
    elif service == "NAT Gateways":
        util_note = "abnormal outbound data-transfer / egress volume surge"
    else:
        util_note = f"unexpected billing escalation (CPU {avg_cpu_window:.1f}%)"

    return (
        f"{service} resource '{resource_id}' ({region}) spiked {peak_multiplier:.2f}x "
        f"above its 168h seasonal baseline over {duration_hours}h, adding "
        f"+${excess_total_usd:,.2f} total (+${excess_hourly_usd:,.2f}/hr) due to {util_note}."
    )


def _detect_resource_anomalies(
    records_by_resource: dict[str, list[TelemetryRecord]],
    ts_index_map: dict[str, int],
    hours_of_week: np.ndarray,
    threshold: float,
) -> list[AnomalyEvent]:
    """Run 168h seasonal decomposition & MAD Modified Z-Score per resource."""
    events: list[AnomalyEvent] = []

    for resource_id, res_records in sorted(records_by_resource.items()):
        res_records_sorted = sorted(res_records, key=lambda r: r.timestamp)
        n = len(res_records_sorted)
        if n < 6:
            continue

        costs = np.array([r.hourly_cost_usd for r in res_records_sorted], dtype=np.float64)
        cpus = np.array([r.cpu_pct for r in res_records_sorted], dtype=np.float64)
        res_how = np.array(
            [hours_of_week[ts_index_map[r.timestamp]] for r in res_records_sorted],
            dtype=np.int64,
        )

        _, baseline = _compute_168h_seasonal_baseline(res_how, costs)
        residuals = costs - baseline
        z_scores, _ = _compute_modified_z_scores(costs, baseline)

        # Positive spend surges exceeding Modified Z-Score threshold & minimum surge ratio
        flagged_pos = [
            i
            for i in range(n)
            if z_scores[i] > threshold
            and residuals[i] > 1e-4
            and costs[i] >= baseline[i] * MIN_SURGE_MULTIPLIER
        ]
        windows = _group_anomaly_indices(flagged_pos, max_gap=1)

        sample = res_records_sorted[0]
        for win in windows:
            start_i, end_i = win[0], win[-1]
            # Span inclusive slice so a 1-hour dip inside a window is reflected in duration
            span = list(range(start_i, end_i + 1))
            win_actual = costs[span]
            win_base = baseline[span]
            win_resid = residuals[span]
            win_z = z_scores[span]

            duration_hours = len(span)
            excess_total = float(np.sum(np.maximum(win_resid, 0.0)))
            excess_hourly = excess_total / duration_hours
            baseline_hourly = float(np.mean(win_base))
            peak_hourly = float(np.max(win_actual))
            peak_mult = float(np.max(win_actual / np.maximum(win_base, 1e-6)))
            max_z = float(np.max(win_z))

            non_win_mask = np.ones(n, dtype=bool)
            non_win_mask[span] = False
            avg_cpu_base = float(np.mean(cpus[non_win_mask])) if np.any(non_win_mask) else float(np.mean(cpus))
            avg_cpu_win = float(np.mean(cpus[span]))

            severity = _classify_severity(duration_hours, max_z, peak_mult, excess_total)
            summary = _build_root_cause_summary(
                resource_id=resource_id,
                service=sample.service,
                region=sample.region,
                duration_hours=duration_hours,
                peak_multiplier=peak_mult,
                excess_total_usd=excess_total,
                excess_hourly_usd=excess_hourly,
                avg_cpu_window=avg_cpu_win,
                avg_cpu_baseline=avg_cpu_base,
            )

            events.append(
                AnomalyEvent(
                    resource_id=resource_id,
                    service=sample.service,
                    instance_type=sample.instance_type,
                    region=sample.region,
                    start_timestamp=res_records_sorted[start_i].timestamp,
                    end_timestamp=res_records_sorted[end_i].timestamp,
                    duration_hours=duration_hours,
                    baseline_hourly_usd=round(baseline_hourly, 4),
                    peak_hourly_usd=round(peak_hourly, 4),
                    excess_hourly_usd=round(excess_hourly, 2),
                    excess_total_usd=round(excess_total, 2),
                    peak_multiplier=round(peak_mult, 2),
                    max_modified_z=round(max_z, 2),
                    severity=severity,
                    root_cause_summary=summary,
                )
            )

    events.sort(key=lambda e: (-e.excess_total_usd, e.start_timestamp, e.resource_id))
    return events


def _build_30d_forecast(
    timestamps_dt: list[datetime],
    actual_hourly: np.ndarray,
    baseline_hourly: np.ndarray,
    profile_168h: np.ndarray,
    is_anomaly_mask: np.ndarray,
    horizon_days: int = 30,
) -> ForecastSummary:
    """Project 30 days forward using the clean 168h seasonal profile and MAD bounds."""
    clean_mask = ~is_anomaly_mask
    if np.sum(clean_mask) < 24:
        clean_mask = np.ones_like(is_anomaly_mask, dtype=bool)

    clean_residuals = actual_hourly[clean_mask] - baseline_hourly[clean_mask]
    med_res = float(np.median(clean_residuals))
    mad_clean = float(np.median(np.abs(clean_residuals - med_res)))
    sigma_hourly = ROBUST_SIGMA_FACTOR * mad_clean
    if sigma_hourly <= 1e-9:
        sigma_hourly = float(np.std(clean_residuals))
    # Minimum 1% relative uncertainty floor so confidence intervals remain meaningful
    sigma_hourly = max(sigma_hourly, 0.01 * float(np.mean(profile_168h)))

    last_dt = timestamps_dt[-1]
    daily_points: list[ForecastPoint] = []
    daily_sigmas: list[float] = []

    for day_idx in range(1, horizon_days + 1):
        day_start = last_dt + timedelta(hours=(day_idx - 1) * 24 + 1)
        day_projected = 0.0
        for h_offset in range(24):
            dt_f = day_start + timedelta(hours=h_offset)
            slot = dt_f.weekday() * 24 + dt_f.hour
            day_projected += float(profile_168h[slot])

        # Horizon uncertainty widens gradually with sqrt(1 + 0.02 * day_idx)
        daily_sigma = math.sqrt(24.0) * sigma_hourly * math.sqrt(1.0 + 0.02 * day_idx)
        daily_sigmas.append(daily_sigma)
        margin_95 = 1.96 * daily_sigma

        daily_points.append(
            ForecastPoint(
                date=day_start.strftime("%Y-%m-%d"),
                day_index=day_idx,
                projected_usd=round(day_projected, 2),
                lower_95_usd=round(max(0.0, day_projected - margin_95), 2),
                upper_95_usd=round(day_projected + margin_95, 2),
            )
        )

    projected_total = sum(p.projected_usd for p in daily_points)
    total_sigma = math.sqrt(sum(s * s for s in daily_sigmas))
    total_margin_95 = 1.96 * total_sigma

    return ForecastSummary(
        horizon_days=horizon_days,
        projected_total_usd=round(projected_total, 2),
        lower_95_total_usd=round(max(0.0, projected_total - total_margin_95), 2),
        upper_95_total_usd=round(projected_total + total_margin_95, 2),
        daily_points=daily_points,
    )


def analyze_spend_anomalies(
    records: Sequence[TelemetryRecord],
    modified_z_threshold: float = DEFAULT_MODIFIED_Z_THRESHOLD,
    forecast_days: int = 30,
) -> AnomalyAnalysis:
    """Decompose multi-cloud spend into a 168h seasonal baseline, detect MAD anomalies,
    isolate offending resources, and produce a 30-day forward spend forecast.
    """
    if not records:
        raise ValueError("Cannot analyze empty telemetry records.")
    if modified_z_threshold <= 0:
        raise ValueError("modified_z_threshold must be positive.")

    # Aggregate hourly spend across all resources
    hourly_totals: dict[str, float] = defaultdict(float)
    records_by_resource: dict[str, list[TelemetryRecord]] = defaultdict(list)

    for rec in records:
        hourly_totals[rec.timestamp] += rec.hourly_cost_usd
        records_by_resource[rec.resource_id].append(rec)

    sorted_timestamps = sorted(hourly_totals.keys())
    timestamps_dt = [_parse_utc(ts) for ts in sorted_timestamps]
    ts_index_map = {ts: idx for idx, ts in enumerate(sorted_timestamps)}

    hours_of_week = np.array(
        [dt.weekday() * 24 + dt.hour for dt in timestamps_dt],
        dtype=np.int64,
    )
    actual_hourly = np.array(
        [hourly_totals[ts] for ts in sorted_timestamps],
        dtype=np.float64,
    )

    profile_168h, baseline_hourly = _compute_168h_seasonal_baseline(
        hours_of_week, actual_hourly
    )
    residuals_hourly = actual_hourly - baseline_hourly
    z_scores_hourly, _ = _compute_modified_z_scores(actual_hourly, baseline_hourly)

    agg_flagged = [
        i
        for i in range(len(sorted_timestamps))
        if z_scores_hourly[i] > modified_z_threshold
        and residuals_hourly[i] > 1e-4
        and actual_hourly[i] >= baseline_hourly[i] * MIN_SURGE_MULTIPLIER
    ]
    is_anomaly_mask = np.zeros(len(sorted_timestamps), dtype=bool)
    for idx in agg_flagged:
        is_anomaly_mask[idx] = True

    hourly_series = [
        HourlySpendPoint(
            timestamp=sorted_timestamps[i],
            actual_usd=round(float(actual_hourly[i]), 4),
            baseline_usd=round(float(baseline_hourly[i]), 4),
            residual_usd=round(float(residuals_hourly[i]), 4),
            modified_z=round(float(z_scores_hourly[i]), 2),
            is_anomaly=bool(is_anomaly_mask[i]),
        )
        for i in range(len(sorted_timestamps))
    ]

    # Per-resource anomaly detection & exact offending resource_id isolation
    resource_anomalies = _detect_resource_anomalies(
        records_by_resource=records_by_resource,
        ts_index_map=ts_index_map,
        hours_of_week=hours_of_week,
        threshold=modified_z_threshold,
    )
    critical_anomalies = [a for a in resource_anomalies if a.severity == "critical"]

    # Cross-reference aggregate anomaly windows to offending resources
    agg_windows = _group_anomaly_indices(agg_flagged, max_gap=1)
    aggregate_anomalies: list[AggregateAnomalyWindow] = []

    for win in agg_windows:
        start_i, end_i = win[0], win[-1]
        span = list(range(start_i, end_i + 1))
        start_ts = sorted_timestamps[start_i]
        end_ts = sorted_timestamps[end_i]

        win_actual = actual_hourly[span]
        win_base = baseline_hourly[span]
        win_resid = residuals_hourly[span]
        win_z = z_scores_hourly[span]

        duration_hours = len(span)
        excess_total = float(np.sum(np.maximum(win_resid, 0.0)))
        excess_hourly = excess_total / duration_hours
        baseline_avg = float(np.mean(win_base))
        peak_hourly = float(np.max(win_actual))
        peak_mult = float(np.max(win_actual / np.maximum(win_base, 1e-6)))
        max_z = float(np.max(win_z))

        # Find per-resource anomalies overlapping this window
        overlapping = [
            ev
            for ev in resource_anomalies
            if not (ev.end_timestamp < start_ts or ev.start_timestamp > end_ts)
        ]
        overlapping.sort(key=lambda e: -e.excess_total_usd)
        offending_ids = [ev.resource_id for ev in overlapping]
        primary_id = offending_ids[0] if offending_ids else "unknown"

        severity = _classify_severity(duration_hours, max_z, peak_mult, excess_total)
        root_cause = (
            f"Aggregate spend surged {peak_mult:.2f}x above seasonal baseline "
            f"(+${excess_total:,.2f} over {duration_hours}h); isolated primary culprit "
            f"'{primary_id}'"
            + (
                f" alongside {', '.join(offending_ids[1:])}"
                if len(offending_ids) > 1
                else ""
            )
            + "."
        )

        aggregate_anomalies.append(
            AggregateAnomalyWindow(
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                duration_hours=duration_hours,
                primary_resource_id=primary_id,
                offending_resource_ids=offending_ids,
                baseline_hourly_usd=round(baseline_avg, 4),
                peak_hourly_usd=round(peak_hourly, 4),
                excess_hourly_usd=round(excess_hourly, 2),
                excess_total_usd=round(excess_total, 2),
                peak_multiplier=round(peak_mult, 2),
                max_modified_z=round(max_z, 2),
                severity=severity,
                root_cause_summary=root_cause,
            )
        )

    forecast = _build_30d_forecast(
        timestamps_dt=timestamps_dt,
        actual_hourly=actual_hourly,
        baseline_hourly=baseline_hourly,
        profile_168h=profile_168h,
        is_anomaly_mask=is_anomaly_mask,
        horizon_days=forecast_days,
    )

    total_actual = float(np.sum(actual_hourly))
    total_baseline = float(np.sum(baseline_hourly))
    total_excess = sum(a.excess_total_usd for a in critical_anomalies)
    if total_excess == 0.0:
        total_excess = sum(a.excess_total_usd for a in resource_anomalies)

    return AnomalyAnalysis(
        total_actual_spend_usd=round(total_actual, 2),
        total_baseline_spend_usd=round(total_baseline, 2),
        total_excess_spend_usd=round(total_excess, 2),
        threshold_modified_z=modified_z_threshold,
        seasonal_profile_168h=[round(float(v), 4) for v in profile_168h],
        anomalies=resource_anomalies,
        critical_anomalies=critical_anomalies,
        aggregate_anomalies=aggregate_anomalies,
        hourly_series=hourly_series,
        forecast=forecast,
    )
