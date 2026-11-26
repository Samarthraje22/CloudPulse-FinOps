"""Tamper-evident SQLite SHA-256 hash-chained simulation audit log."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    """Single immutable simulation record in the SHA-256 audit chain."""

    id: int
    created_at: str
    source: str
    selected_rec_ids: list[str]
    current_monthly_usd: float
    optimized_monthly_usd: float
    annual_savings_usd: float
    savings_pct: float
    sla_headroom_score: float
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AuditLogSnapshot:
    """Recent audit entries paired with full cryptographic chain integrity status."""

    chain_valid: bool
    total_entries: int
    verified_entries: int
    broken_entry_ids: list[int]
    entries: list[AuditEntry]

    def to_dict(self) -> dict[str, object]:
        return {
            "chain_valid": self.chain_valid,
            "total_entries": self.total_entries,
            "verified_entries": self.verified_entries,
            "broken_entry_ids": self.broken_entry_ids,
            "entries": [e.to_dict() for e in self.entries],
        }


def resolve_audit_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve SQLite database path, using ``/tmp`` on Vercel or read-only filesystems."""
    if db_path is not None:
        return Path(db_path)
    if os.getenv("VERCEL") or os.getenv("VERCEL_ENV") or not os.access(".", os.W_OK):
        return Path("/tmp/cloudpulse_audit.db")
    return Path("cloudpulse_audit.db")


def _connect(db_path: Path) -> sqlite3.Connection:
    if not db_path.parent.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS simulation_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source TEXT NOT NULL,
            selected_rec_ids TEXT NOT NULL,
            current_monthly_usd REAL NOT NULL,
            optimized_monthly_usd REAL NOT NULL,
            annual_savings_usd REAL NOT NULL,
            savings_pct REAL NOT NULL,
            sla_headroom_score REAL NOT NULL,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _compute_entry_hash(
    *,
    created_at: str,
    source: str,
    selected_rec_ids: Sequence[str],
    current_monthly_usd: float,
    optimized_monthly_usd: float,
    annual_savings_usd: float,
    savings_pct: float,
    sla_headroom_score: float,
    prev_hash: str,
) -> str:
    payload = {
        "created_at": created_at,
        "source": source,
        "selected_rec_ids": list(selected_rec_ids),
        "current_monthly_usd": round(float(current_monthly_usd), 2),
        "optimized_monthly_usd": round(float(optimized_monthly_usd), 2),
        "annual_savings_usd": round(float(annual_savings_usd), 2),
        "savings_pct": round(float(savings_pct), 2),
        "sla_headroom_score": round(float(sla_headroom_score), 1),
        "prev_hash": prev_hash,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_simulation_audit(
    *,
    source: str,
    selected_rec_ids: Sequence[str],
    current_monthly_usd: float,
    optimized_monthly_usd: float,
    annual_savings_usd: float,
    savings_pct: float,
    sla_headroom_score: float,
    db_path: str | Path | None = None,
) -> AuditEntry:
    """Append a hash-chained optimization simulation entry to SQLite."""
    target_path = resolve_audit_db_path(db_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    rec_ids_list = list(selected_rec_ids)

    with closing(_connect(target_path)) as conn:
        last_row = conn.execute(
            "SELECT entry_hash FROM simulation_audit ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(last_row["entry_hash"]) if last_row else GENESIS_HASH

        entry_hash = _compute_entry_hash(
            created_at=created_at,
            source=source,
            selected_rec_ids=rec_ids_list,
            current_monthly_usd=current_monthly_usd,
            optimized_monthly_usd=optimized_monthly_usd,
            annual_savings_usd=annual_savings_usd,
            savings_pct=savings_pct,
            sla_headroom_score=sla_headroom_score,
            prev_hash=prev_hash,
        )

        cur = conn.execute(
            """
            INSERT INTO simulation_audit (
                created_at, source, selected_rec_ids,
                current_monthly_usd, optimized_monthly_usd,
                annual_savings_usd, savings_pct, sla_headroom_score,
                prev_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source,
                json.dumps(rec_ids_list),
                round(float(current_monthly_usd), 2),
                round(float(optimized_monthly_usd), 2),
                round(float(annual_savings_usd), 2),
                round(float(savings_pct), 2),
                round(float(sla_headroom_score), 1),
                prev_hash,
                entry_hash,
            ),
        )
        conn.commit()
        entry_id = int(cur.lastrowid)

    return AuditEntry(
        id=entry_id,
        created_at=created_at,
        source=source,
        selected_rec_ids=rec_ids_list,
        current_monthly_usd=round(float(current_monthly_usd), 2),
        optimized_monthly_usd=round(float(optimized_monthly_usd), 2),
        annual_savings_usd=round(float(annual_savings_usd), 2),
        savings_pct=round(float(savings_pct), 2),
        sla_headroom_score=round(float(sla_headroom_score), 1),
        prev_hash=prev_hash,
        entry_hash=entry_hash,
    )


def verify_audit_chain(
    db_path: str | Path | None = None,
) -> tuple[bool, int, int, list[int]]:
    """Verify the full SHA-256 hash chain from genesis to latest row."""
    target_path = resolve_audit_db_path(db_path)
    with closing(_connect(target_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM simulation_audit ORDER BY id ASC"
        ).fetchall()

    expected_prev = GENESIS_HASH
    verified = 0
    broken_ids: list[int] = []

    for row in rows:
        row_id = int(row["id"])
        rec_ids = json.loads(row["selected_rec_ids"])
        expected_hash = _compute_entry_hash(
            created_at=str(row["created_at"]),
            source=str(row["source"]),
            selected_rec_ids=rec_ids,
            current_monthly_usd=float(row["current_monthly_usd"]),
            optimized_monthly_usd=float(row["optimized_monthly_usd"]),
            annual_savings_usd=float(row["annual_savings_usd"]),
            savings_pct=float(row["savings_pct"]),
            sla_headroom_score=float(row["sla_headroom_score"]),
            prev_hash=str(row["prev_hash"]),
        )
        if str(row["prev_hash"]) != expected_prev or str(row["entry_hash"]) != expected_hash:
            broken_ids.append(row_id)
        else:
            verified += 1
        expected_prev = str(row["entry_hash"])

    total = len(rows)
    return (len(broken_ids) == 0, total, verified, broken_ids)


def get_audit_log(
    limit: int = 25,
    db_path: str | Path | None = None,
) -> AuditLogSnapshot:
    """Fetch recent audit ledger entries along with cryptographic verification status."""
    target_path = resolve_audit_db_path(db_path)
    chain_valid, total, verified, broken_ids = verify_audit_chain(target_path)

    with closing(_connect(target_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM simulation_audit ORDER BY id DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()

    entries = [
        AuditEntry(
            id=int(row["id"]),
            created_at=str(row["created_at"]),
            source=str(row["source"]),
            selected_rec_ids=json.loads(row["selected_rec_ids"]),
            current_monthly_usd=float(row["current_monthly_usd"]),
            optimized_monthly_usd=float(row["optimized_monthly_usd"]),
            annual_savings_usd=float(row["annual_savings_usd"]),
            savings_pct=float(row["savings_pct"]),
            sla_headroom_score=float(row["sla_headroom_score"]),
            prev_hash=str(row["prev_hash"]),
            entry_hash=str(row["entry_hash"]),
        )
        for row in rows
    ]

    return AuditLogSnapshot(
        chain_valid=chain_valid,
        total_entries=total,
        verified_entries=verified,
        broken_entry_ids=broken_ids,
        entries=entries,
    )
