"""SQLite-backed manifest — single source of truth for every pipeline record.

The manifest tracks every image through its full lifecycle: fetched → deduped →
quality_scored → pii_scrubbed → safety_classified → recaptioned → structured →
routed → encoded → audited → training_pool | excluded_*.

All mutations are logged with timestamp, stage, and reason for full audit trail.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import uuid
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any

from data_forge.logging_setup import get_logger

log = get_logger("manifest")

# Valid status transitions
VALID_STATUSES = frozenset([
    "fetched",
    "deduped",
    "quality_scored",
    "pii_scrubbed",
    "safety_classified",
    "recaptioned",
    "structured",
    "routed",
    "encoded",
    "audited",
    "training_pool",
    "heldout",
    "excluded_duplicate",
    "excluded_low_quality",
    "excluded_unsafe",
    "excluded_pending_review",
    "excluded_failed",
    "overflow_excluded",
])

# Statuses that stop further processing
TERMINAL_STATUSES = frozenset([
    "training_pool",
    "audited",
    "heldout",
    "excluded_duplicate",
    "excluded_low_quality",
    "excluded_unsafe",
    "excluded_pending_review",
    "excluded_failed",
    "overflow_excluded",
])

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS records (
    id                    TEXT PRIMARY KEY,
    source_dataset        TEXT NOT NULL,
    source_file           TEXT,
    status                TEXT NOT NULL DEFAULT 'fetched',
    image_path            TEXT,
    scrubbed_image_path   TEXT,
    content_hash_sha256   TEXT,
    perceptual_hash       TEXT,
    image_width           INTEGER,
    image_height          INTEGER,
    file_size_bytes       INTEGER,
    license_verified      INTEGER,  -- 0/1 boolean
    license_output_json   TEXT,     -- JSON blob
    aesthetic_score       REAL,
    quality_output_json   TEXT,
    pii_scrubbed          INTEGER,  -- 0/1 boolean
    pii_detections_json   TEXT,     -- JSON array
    safety_tier           TEXT,
    safety_output_json    TEXT,
    caption               TEXT,
    caption_output_json   TEXT,
    source_caption        TEXT,     -- Original caption/label from the source
                                     -- dataset (e.g. Screen2Words, PD12M/CC12M's
                                     -- own metadata) — a PRIOR for s05_recaption,
                                     -- distinct from `caption`, which holds the
                                     -- pipeline's own VLM-generated dense caption.
                                     -- Previously captured by fetcher.py but
                                     -- silently dropped by bulk_create_records
                                     -- (dict key never read there) — genuinely
                                     -- never stored anywhere until this fix.
     provenance_url        TEXT,
     source_revision       TEXT,
     source_record_id      TEXT,
     source_group_id       TEXT,
     group_id              TEXT,
     canonical_id          TEXT,
     source_provenance_json TEXT,
     source_metadata_json  TEXT,
     source_structure_json TEXT,
     ocr_output_json       TEXT,
    structure_output_json TEXT,
    domain                TEXT,
    shard_id              TEXT,
    encoding_paths_json   TEXT,     -- JSON dict
    audit_output_json     TEXT,
    critique_output_json  TEXT,     -- Critic Tier (Gemma 4) structured critique
    exclusion_reason      TEXT,
    duplicate_of          TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_records_status ON records(status);
CREATE INDEX IF NOT EXISTS idx_records_source ON records(source_dataset);
CREATE INDEX IF NOT EXISTS idx_records_source_status ON records(source_dataset, status);
-- Composite index added alongside query_by_status_and_dataset() — the two
-- single-column indexes above can't be combined as efficiently by SQLite's
-- query planner as one covering both columns for this exact lookup pattern.
CREATE INDEX IF NOT EXISTS idx_records_domain ON records(domain);
CREATE INDEX IF NOT EXISTS idx_records_shard ON records(shard_id);
CREATE INDEX IF NOT EXISTS idx_records_hash ON records(content_hash_sha256);

CREATE TABLE IF NOT EXISTS stage_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id   TEXT NOT NULL,
    stage       TEXT NOT NULL,
    old_status  TEXT,
    new_status  TEXT NOT NULL,
    reason      TEXT,
    timestamp   TEXT NOT NULL,
    FOREIGN KEY (record_id) REFERENCES records(id)
);

CREATE INDEX IF NOT EXISTS idx_history_record ON stage_history(record_id);
CREATE INDEX IF NOT EXISTS idx_history_stage ON stage_history(stage);

CREATE TABLE IF NOT EXISTS dataset_versions (
    version_id   TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    record_count INTEGER,
    notes        TEXT
);
"""


@dataclass
class ManifestRecord:
    """In-memory representation of a single manifest record."""

    id: str
    source_dataset: str
    source_file: str | None = None
    status: str = "fetched"
    image_path: str | None = None
    scrubbed_image_path: str | None = None
    content_hash_sha256: str | None = None
    perceptual_hash: str | None = None
    image_width: int | None = None
    image_height: int | None = None
    file_size_bytes: int | None = None
    license_verified: bool | None = None
    license_output: dict[str, Any] | None = None
    aesthetic_score: float | None = None
    quality_output: dict[str, Any] | None = None
    pii_scrubbed: bool | None = None
    pii_detections: list[str] | None = None
    safety_tier: str | None = None
    safety_output: dict[str, Any] | None = None
    caption: str | None = None
    caption_output: dict[str, Any] | None = None
    source_caption: str | None = None
    provenance_url: str | None = None
    source_revision: str | None = None
    source_record_id: str | None = None
    source_group_id: str | None = None
    group_id: str | None = None
    canonical_id: str | None = None
    source_provenance: dict[str, Any] | None = None
    source_metadata: dict[str, Any] | None = None
    source_structure: Any = None
    ocr_output: dict[str, Any] | None = None
    structure_output: dict[str, Any] | None = None
    domain: str | None = None
    shard_id: str | None = None
    encoding_paths: dict[str, str] | None = None
    audit_output: dict[str, Any] | None = None
    critique_output: dict[str, Any] | None = None
    exclusion_reason: str | None = None
    duplicate_of: str | None = None
    created_at: str = ""
    updated_at: str = ""


_last_iso_timestamp = 0.0
_iso_timestamp_lock = threading.Lock()


def _now_iso() -> str:
    global _last_iso_timestamp
    with _iso_timestamp_lock:
        t = time.time()
        if t <= _last_iso_timestamp:
            t = _last_iso_timestamp + 0.000001
        _last_iso_timestamp = t
        return datetime.fromtimestamp(t, tz=timezone.utc).isoformat()


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _json_dumps(obj: Any) -> str | None:
    if obj is None:
        return None
    sanitized = _sanitize_for_json(obj)
    return json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"))


def _json_loads(s: str | None) -> Any:
    if s is None or not s.strip():
        return None
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        log.warning("manifest_corrupted_json_blob", raw_snippet=s[:100], error=str(e))
        return None



def _norm_manifest_path(val: str | None) -> str | None:
    if os.name != "nt" and isinstance(val, str) and "\\" in val:
        return val.replace("\\", "/")
    return val


def _row_to_record(row: sqlite3.Row) -> ManifestRecord:
    raw_enc = _json_loads(row["encoding_paths_json"])
    if os.name != "nt" and isinstance(raw_enc, dict):
        raw_enc = {k: (_norm_manifest_path(v) if isinstance(v, str) else v) for k, v in raw_enc.items()}
    return ManifestRecord(
        id=row["id"],
        source_dataset=row["source_dataset"],
        source_file=row["source_file"],
        status=row["status"],
        image_path=_norm_manifest_path(row["image_path"]),
        scrubbed_image_path=_norm_manifest_path(row["scrubbed_image_path"]),
        content_hash_sha256=row["content_hash_sha256"],
        perceptual_hash=row["perceptual_hash"],
        image_width=row["image_width"],
        image_height=row["image_height"],
        file_size_bytes=row["file_size_bytes"],
        license_verified=bool(row["license_verified"]) if row["license_verified"] is not None else None,
        license_output=_json_loads(row["license_output_json"]),
        aesthetic_score=row["aesthetic_score"],
        quality_output=_json_loads(row["quality_output_json"]),
        pii_scrubbed=bool(row["pii_scrubbed"]) if row["pii_scrubbed"] is not None else None,
        pii_detections=_json_loads(row["pii_detections_json"]),
        safety_tier=row["safety_tier"],
        safety_output=_json_loads(row["safety_output_json"]),
        caption=row["caption"],
        caption_output=_json_loads(row["caption_output_json"]),
        source_caption=row["source_caption"],
        provenance_url=row["provenance_url"],
        source_revision=row["source_revision"],
        source_record_id=row["source_record_id"],
        source_group_id=row["source_group_id"],
        group_id=row["group_id"],
        canonical_id=row["canonical_id"],
        source_provenance=_json_loads(row["source_provenance_json"]),
        source_metadata=_json_loads(row["source_metadata_json"]),
        source_structure=_json_loads(row["source_structure_json"]),
        ocr_output=_json_loads(row["ocr_output_json"]),
        structure_output=_json_loads(row["structure_output_json"]),
        domain=row["domain"],
        shard_id=row["shard_id"],
        encoding_paths=raw_enc,
        audit_output=_json_loads(row["audit_output_json"]),
        critique_output=_json_loads(row["critique_output_json"]),
        exclusion_reason=row["exclusion_reason"],
        duplicate_of=row["duplicate_of"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class Manifest:
    """SQLite-backed manifest for pipeline record tracking.

    Thread-safety: each Manifest instance owns one connection.
    For concurrent access (e.g., multi-worker), use separate instances
    with WAL mode (enabled by default).
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        is_existing = db_path.is_file() and db_path.stat().st_size > 0
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level="IMMEDIATE")
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA cache_size=-4194304")  # 4 GB in-memory page cache (tuned for 128GB RAM)
        self._conn.execute("PRAGMA temp_store=MEMORY")
        self._conn.execute("PRAGMA mmap_size=17179869184")  # 16 GB memory-mapped I/O for zero-copy queries
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=30000")  # 30s lock wait tolerance for heavy concurrent transactions
        self._conn.execute("PRAGMA wal_autocheckpoint=10000")
        if is_existing:
            ok, msgs = self.check_integrity(full=False)
            if not ok:
                log.error("manifest_db_corrupted_on_open", db_path=str(db_path), msgs=msgs)
                raise sqlite3.DatabaseError(f"Manifest SQLite database is corrupted: {msgs}")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()
        self._run_column_migrations()
        log.info("manifest_opened", db_path=str(db_path))

    def check_integrity(self, full: bool = False) -> tuple[bool, list[str]]:
        """Verify the SQLite database pages and indexes for corruption.

        Runs PRAGMA quick_check (or PRAGMA integrity_check if full=True).
        Returns (is_healthy, messages).
        """
        pragma = "integrity_check" if full else "quick_check"
        cur = self._conn.execute(f"PRAGMA {pragma}")
        rows = [r[0] for r in cur.fetchall()]
        is_ok = len(rows) == 1 and rows[0].lower() == "ok"
        if not is_ok:
            log.error("manifest_integrity_check_failed", pragma=pragma, messages=rows)
        return is_ok, rows


    def _run_column_migrations(self) -> None:
        """Add any columns introduced after a manifest.db already existed.

        BUG FIX / COMPLETENESS GAP: this repo had no migration mechanism at
        all — `CREATE TABLE IF NOT EXISTS` only ever creates the table on
        the very first run against a fresh db_path. Any manifest.db created
        before this revision (or before any future column addition) would
        silently keep its old schema forever; the new `critique_output_json`
        column added in this revision would raise `sqlite3.OperationalError:
        no such column` the first time anything tried to write to it on an
        existing database, rather than failing at startup where it's
        obvious what's wrong. This runs a small set of idempotent
        `ALTER TABLE ... ADD COLUMN` statements, tolerating the "duplicate
        column" error SQLite raises when a column already exists (there is
        no `ADD COLUMN IF NOT EXISTS` in SQLite).
        """
        migrations = [
            ("records", "critique_output_json", "TEXT"),
            ("records", "source_caption", "TEXT"),
            ("records", "provenance_url", "TEXT"),
            ("records", "source_revision", "TEXT"),
            ("records", "source_record_id", "TEXT"),
            ("records", "source_group_id", "TEXT"),
            ("records", "group_id", "TEXT"),
            ("records", "canonical_id", "TEXT"),
            ("records", "source_provenance_json", "TEXT"),
            ("records", "source_metadata_json", "TEXT"),
            ("records", "source_structure_json", "TEXT"),
        ]
        for table, column, col_type in migrations:
            try:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
                self._conn.commit()
                log.info("manifest_migration_applied", table=table, column=column)
            except sqlite3.OperationalError as e:
                if "duplicate column" not in str(e).lower():
                    raise  # some other, real error — don't swallow it
                # Column already exists (fresh DB created via _SCHEMA_SQL
                # above already has it, or a prior run already migrated) —
                # nothing to do.
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_records_canonical ON records(canonical_id)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_records_source_group ON records(source_dataset, source_group_id)")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Cursor, None, None]:
        cursor = self._conn.cursor()
        try:
            yield cursor
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # ── Record CRUD ──────────────────────────────────────────────────────

    def create_record(
        self,
        source_dataset: str,
        source_file: str | None = None,
        image_path: str | None = None,
        **kwargs: Any,
    ) -> ManifestRecord:
        """Insert a new record with status='fetched'."""
        record_id = str(uuid.uuid4())
        now = _now_iso()

        cols = ["id", "source_dataset", "source_file", "status", "image_path", "created_at", "updated_at"]
        vals = [record_id, source_dataset, source_file, "fetched", image_path, now, now]

        json_fields = {
            "license_output": "license_output_json", "quality_output": "quality_output_json",
            "pii_detections": "pii_detections_json", "safety_output": "safety_output_json",
            "caption_output": "caption_output_json", "ocr_output": "ocr_output_json",
            "structure_output": "structure_output_json", "encoding_paths": "encoding_paths_json",
            "audit_output": "audit_output_json", "critique_output": "critique_output_json",
            "source_metadata": "source_metadata_json", "source_structure": "source_structure_json",
            "source_provenance": "source_provenance_json",
        }
        bool_fields = {"license_verified", "pii_scrubbed"}
        allowed_fields = {field.name for field in fields(ManifestRecord)}
        for key, value in kwargs.items():
            if key not in allowed_fields:
                continue
            column = json_fields.get(key, key)
            if column in cols:
                continue
            cols.append(column)
            if key in json_fields:
                vals.append(_json_dumps(value))
            elif key in bool_fields:
                vals.append(None if value is None else int(bool(value)))
            else:
                vals.append(value)

        col_str = ", ".join(cols)
        placeholder_str = ", ".join("?" for _ in cols)

        with self._transaction() as cur:
            cur.execute(
                f"INSERT INTO records ({col_str}) VALUES ({placeholder_str})",
                vals,
            )
            # Log creation in stage history
            cur.execute(
                """INSERT INTO stage_history
                   (record_id, stage, old_status, new_status, reason, timestamp)
                   VALUES (?, 'fetch', NULL, 'fetched', 'record created', ?)""",
                (record_id, now),
            )

        rec = self.get_record(record_id)
        if rec is None:
            raise RuntimeError(f"Failed to fetch record immediately after creation: {record_id}")
        return rec

    def get_record(self, record_id: str) -> ManifestRecord | None:
        cur = self._conn.execute("SELECT * FROM records WHERE id = ?", (record_id,))
        row = cur.fetchone()
        return _row_to_record(row) if row else None

    def update_record(
        self,
        record_id: str,
        stage: str,
        new_status: str | None = None,
        reason: str | None = None,
        **fields: Any,
    ) -> None:
        """Update a record's fields and optionally transition its status.

        All JSON-typed fields (license_output, safety_output, etc.) are
        automatically serialized from dicts/lists.
        """
        if new_status and new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {new_status}")

        now = _now_iso()
        set_clauses = ["updated_at = ?"]
        params: list[Any] = [now]

        if new_status:
            set_clauses.append("status = ?")
            params.append(new_status)

        # Map Python field names to DB column names
        json_fields = {
            "license_output": "license_output_json",
            "quality_output": "quality_output_json",
            "pii_detections": "pii_detections_json",
            "safety_output": "safety_output_json",
            "caption_output": "caption_output_json",
            "ocr_output": "ocr_output_json",
            "structure_output": "structure_output_json",
            "encoding_paths": "encoding_paths_json",
            "audit_output": "audit_output_json",
            "critique_output": "critique_output_json",
            "source_metadata": "source_metadata_json",
            "source_structure": "source_structure_json",
            "source_provenance": "source_provenance_json",
        }
        bool_fields = {"license_verified", "pii_scrubbed"}

        for key, value in fields.items():
            col = json_fields.get(key, key)
            if key in json_fields:
                set_clauses.append(f"{col} = ?")
                params.append(_json_dumps(value))
            elif key in bool_fields:
                set_clauses.append(f"{col} = ?")
                params.append(1 if value else 0)
            else:
                set_clauses.append(f"{col} = ?")
                params.append(value)

        params.append(record_id)

        with self._transaction() as cur:
            cur.execute(
                f"UPDATE records SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            if new_status:
                # Get old status for history
                row = cur.execute(
                    "SELECT status FROM records WHERE id = ?", (record_id,)
                ).fetchone()
                old_status = row["status"] if row else None
                cur.execute(
                    """INSERT INTO stage_history
                       (record_id, stage, old_status, new_status, reason, timestamp)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (record_id, stage, old_status, new_status, reason, now),
                )

    def bulk_update_records(
        self,
        updates: list[dict[str, Any]],
        stage: str,
    ) -> None:
        """High-performance atomic bulk-update for multiple records in a single SQLite transaction.

        Each update dict must contain 'id' (or 'record_id'), optional 'new_status',
        optional 'reason', and any additional fields (quality_output, aesthetic_score,
        safety_output, etc.).
        """
        if not updates:
            return

        now = _now_iso()
        json_fields = {
            "license_output": "license_output_json",
            "quality_output": "quality_output_json",
            "pii_detections": "pii_detections_json",
            "safety_output": "safety_output_json",
            "caption_output": "caption_output_json",
            "ocr_output": "ocr_output_json",
            "structure_output": "structure_output_json",
            "encoding_paths": "encoding_paths_json",
            "audit_output": "audit_output_json",
            "critique_output": "critique_output_json",
            "source_metadata": "source_metadata_json",
            "source_structure": "source_structure_json",
            "source_provenance": "source_provenance_json",
        }
        bool_fields = {"license_verified", "pii_scrubbed"}

        with self._transaction() as cur:
            # Batch pre-fetch old statuses for records with new_status to avoid N individual SELECTs
            status_update_ids = [
                item.get("id") or item.get("record_id")
                for item in updates
                if item.get("new_status") and (item.get("id") or item.get("record_id"))
            ]
            old_statuses: dict[str, str | None] = {}
            if status_update_ids:
                for i in range(0, len(status_update_ids), 500):
                    chunk = status_update_ids[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    for row in cur.execute(
                        f"SELECT id, status FROM records WHERE id IN ({placeholders})", chunk
                    ).fetchall():
                        old_statuses[row["id"]] = row["status"]

            history_rows: list[tuple[str, str, str | None, str, str | None, str]] = []
            grouped_updates: dict[str, list[list[Any]]] = {}

            for item in updates:
                rec_id = item.get("id") or item.get("record_id")
                if not rec_id:
                    continue
                new_status = item.get("new_status")
                if new_status and new_status not in VALID_STATUSES:
                    raise ValueError(f"Invalid status: {new_status}")

                reason = item.get("reason")
                old_status = old_statuses.get(rec_id) if new_status else None

                # Determine sorted field keys excluding control keys
                extra_keys = tuple(sorted(
                    k for k in item.keys()
                    if k not in ("id", "record_id", "new_status", "reason", "stage")
                ))

                # Build SQL statement for this signature
                set_clauses = ["updated_at = ?"]
                if new_status:
                    set_clauses.append("status = ?")
                for k in extra_keys:
                    col = json_fields.get(k, k)
                    set_clauses.append(f"{col} = ?")
                sql = f"UPDATE records SET {', '.join(set_clauses)} WHERE id = ?"

                # Build parameter row
                params: list[Any] = [now]
                if new_status:
                    params.append(new_status)
                for k in extra_keys:
                    v = item[k]
                    if k in json_fields:
                        params.append(_json_dumps(v))
                    elif k in bool_fields:
                        params.append(1 if v else 0)
                    else:
                        params.append(v)
                params.append(rec_id)

                grouped_updates.setdefault(sql, []).append(params)

                if new_status:
                    history_rows.append((rec_id, stage, old_status, new_status, reason, now))

            for sql, param_batches in grouped_updates.items():
                cur.executemany(sql, param_batches)

            if history_rows:
                cur.executemany(
                    """INSERT INTO stage_history
                       (record_id, stage, old_status, new_status, reason, timestamp)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    history_rows,
                )

    def bulk_create_records(
        self,
        records: list[dict[str, Any]],
        source_dataset: str,
        license_verified: bool | None = None,
    ) -> int:
        """Bulk-insert records for a dataset fetch. Returns count inserted."""
        if not records:
            return 0
        now = _now_iso()
        batch_data = [
            (
                str(uuid.uuid4()),
                source_dataset,
                rec.get("source_file"),
                rec.get("image_path"),
                rec.get("content_hash_sha256"),
                rec.get("image_width"),
                rec.get("image_height"),
                None if license_verified is None else int(license_verified),
                rec.get("file_size_bytes"),
                rec.get("source_caption"),
                rec.get("provenance_url"),
                rec.get("source_revision"),
                rec.get("source_record_id"),
                rec.get("source_group_id") or rec.get("group_id"),
                rec.get("group_id") or rec.get("source_group_id"),
                rec.get("canonical_id"),
                _json_dumps(rec.get("source_provenance")),
                _json_dumps(rec.get("source_metadata")),
                _json_dumps(rec.get("source_structure")),
                _json_dumps(rec.get("license_output")),
                now,
                now,
            )
            for rec in records
        ]
        with self._transaction() as cur:
            cur.executemany(
                """INSERT INTO records
                   (id, source_dataset, source_file, status, image_path,
                    content_hash_sha256, image_width, image_height, license_verified,
                     file_size_bytes, source_caption, provenance_url, source_revision,
                     source_record_id, source_group_id, group_id, canonical_id,
                     source_provenance_json, source_metadata_json, source_structure_json,
                     license_output_json, created_at, updated_at)
                   VALUES (?, ?, ?, 'fetched', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                batch_data,
            )
        inserted = len(batch_data)
        log.info(
            "bulk_created",
            source_dataset=source_dataset,
            count=inserted,
        )
        return inserted

    def bulk_update_status(
        self,
        record_ids: list[str],
        new_status: str,
        stage: str,
        reason: str | None = None,
    ) -> None:
        """Bulk-transition status for multiple records in a single transaction."""
        if not record_ids:
            return
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {new_status}")

        now = _now_iso()
        with self._transaction() as cur:
            chunk_size = 500
            for i in range(0, len(record_ids), chunk_size):
                batch = record_ids[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                rows = cur.execute(
                    f"SELECT id, status FROM records WHERE id IN ({placeholders})",
                    batch,
                ).fetchall()
                old_status_map = {r["id"]: r["status"] for r in rows}

                cur.execute(
                    f"UPDATE records SET status = ?, updated_at = ? WHERE id IN ({placeholders})",
                    [new_status, now, *batch],
                )

                history_rows = [
                    (rec_id, stage, old_status_map.get(rec_id), new_status, reason, now)
                    for rec_id in batch
                ]
                cur.executemany(
                    """INSERT INTO stage_history
                       (record_id, stage, old_status, new_status, reason, timestamp)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    history_rows,
                )
        log.debug("bulk_status_updated", count=len(record_ids), new_status=new_status, stage=stage)

    def bulk_mark_duplicates(
        self,
        duplicates: list[dict[str, Any]],
        stage: str,
    ) -> None:
        """Bulk-mark records as excluded duplicates in a single transaction."""
        if not duplicates:
            return

        now = _now_iso()
        with self._transaction() as cur:
            chunk_size = 500
            for i in range(0, len(duplicates), chunk_size):
                batch = duplicates[i : i + chunk_size]
                batch_ids = [d["record_id"] for d in batch]
                placeholders = ",".join("?" for _ in batch_ids)
                rows = cur.execute(
                    f"SELECT id, status FROM records WHERE id IN ({placeholders})",
                    batch_ids,
                ).fetchall()
                old_status_map = {r["id"]: r["status"] for r in rows}

                update_rows = [
                    (
                        d["duplicate_of"],
                        d.get("exclusion_reason", "semantic_duplicate"),
                        now,
                        d["record_id"],
                    )
                    for d in batch
                ]
                cur.executemany(
                    """UPDATE records
                       SET status = 'excluded_duplicate',
                           duplicate_of = ?,
                           exclusion_reason = ?,
                           updated_at = ?
                       WHERE id = ?""",
                    update_rows,
                )
                history_rows = [
                    (
                        d["record_id"],
                        stage,
                        old_status_map.get(d["record_id"]),
                        "excluded_duplicate",
                        d.get("reason", f"Duplicate of {d['duplicate_of']}"),
                        now,
                    )
                    for d in batch
                ]
                cur.executemany(
                    """INSERT INTO stage_history
                       (record_id, stage, old_status, new_status, reason, timestamp)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    history_rows,
                )
        log.debug("bulk_duplicates_marked", count=len(duplicates), stage=stage)

    def bulk_mark_failed(
        self,
        record_ids: list[str],
        stage: str,
        reason: str,
    ) -> None:
        """Bulk-mark records as excluded_failed in a single transaction."""
        if not record_ids:
            return

        now = _now_iso()
        with self._transaction() as cur:
            chunk_size = 500
            for i in range(0, len(record_ids), chunk_size):
                batch = record_ids[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                rows = cur.execute(
                    f"SELECT id, status FROM records WHERE id IN ({placeholders})",
                    batch,
                ).fetchall()
                old_status_map = {r["id"]: r["status"] for r in rows}

                cur.execute(
                    f"""UPDATE records
                        SET status = 'excluded_failed',
                            exclusion_reason = ?,
                            updated_at = ?
                        WHERE id IN ({placeholders})""",
                    [reason, now, *batch],
                )

                history_rows = [
                    (r_id, stage, old_status_map.get(r_id), "excluded_failed", reason, now)
                    for r_id in batch
                ]
                cur.executemany(
                    """INSERT INTO stage_history
                       (record_id, stage, old_status, new_status, reason, timestamp)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    history_rows,
                )
        log.debug("bulk_failed_marked", count=len(record_ids), stage=stage, reason=reason)

    def bulk_update_content_hashes(self, hash_pairs: list[tuple[str, str]]) -> None:
        """Bulk-update content_hash_sha256 for records in a single transaction."""
        if not hash_pairs:
            return
        now = _now_iso()
        with self._transaction() as cur:
            cur.executemany(
                "UPDATE records SET content_hash_sha256 = ?, updated_at = ? WHERE id = ?",
                [(h, now, r_id) for r_id, h in hash_pairs],
            )
        log.debug("bulk_content_hashes_updated", count=len(hash_pairs))

    def bulk_update_hashes(self, hash_triples: list[tuple[str, str, str | None]]) -> None:
        """Bulk-update content_hash_sha256 and perceptual_hash for records in a single transaction."""
        if not hash_triples:
            return
        now = _now_iso()
        with self._transaction() as cur:
            cur.executemany(
                "UPDATE records SET content_hash_sha256 = ?, perceptual_hash = ?, updated_at = ? WHERE id = ?",
                [(sha, phash, now, r_id) for r_id, sha, phash in hash_triples],
            )
        log.debug("bulk_hashes_updated", count=len(hash_triples))

    # ── Queries ───────────────────────────────────────────────────────────

    def query_by_status(
        self, status: str, limit: int | None = None
    ) -> list[ManifestRecord]:
        sql = "SELECT * FROM records WHERE status = ?"
        params: list[Any] = [status]
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def query_by_status_and_dataset(
        self, status: str, source_dataset: str, limit: int | None = None
    ) -> list[ManifestRecord]:
        """Same as query_by_status, scoped to one source dataset at the SQL level.

        BUG FIX: s01_fetch.py's license-verification loop previously called
        `query_by_status("fetched")` — a full-table scan across every
        already-fetched record from every dataset processed so far — once
        per dataset entry in datasets.yaml, then filtered down to the
        current dataset in Python. That's O(datasets x total_fetched_records)
        instead of O(records in this dataset), which turns into a genuine
        bottleneck at the corpus scale this pipeline targets (PD12M/CC12M
        alone contribute hundreds of thousands of rows post-sampling — see
        fetcher.py's url_list path). This pushes the filter into the SQL
        WHERE clause and uses the new (source_dataset, status) composite
        index instead of loading everything into Python first.
        """
        sql = "SELECT * FROM records WHERE status = ? AND source_dataset = ?"
        params: list[Any] = [status, source_dataset]
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def query_by_dataset(
        self, source_dataset: str, limit: int | None = None
    ) -> list[ManifestRecord]:
        """All records for one source dataset, any status.

        New for uicrit_join.py / s01_5_uicrit_join.py: the UICrit join
        needs to match against RICO records regardless of what stage
        they've since progressed to (a record already past "structured"
        by the time the join runs is still a valid join target — the
        join only writes `critique_output`, it doesn't touch `status`).
        `query_by_status_and_dataset` can't express "any status", hence
        this sibling rather than overloading that method's signature.
        """
        sql = "SELECT * FROM records WHERE source_dataset = ?"
        params: list[Any] = [source_dataset]
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def query_stems_by_dataset(
        self, source_dataset: str
    ) -> list[tuple[str, str]]:
        """Fast projection returning only (id, source_file) without JSON deserialization."""
        sql = "SELECT id, source_file FROM records WHERE source_dataset = ?"
        rows = self._conn.execute(sql, (source_dataset,)).fetchall()
        return [(r["id"], r["source_file"]) for r in rows if r["source_file"]]

    def query_by_statuses(self, statuses: list[str]) -> list[ManifestRecord]:
        placeholders = ",".join("?" for _ in statuses)
        sql = f"SELECT * FROM records WHERE status IN ({placeholders})"
        rows = self._conn.execute(sql, statuses).fetchall()
        return [_row_to_record(r) for r in rows]

    def get_active_records(self) -> list[ManifestRecord]:
        """Records not in a terminal/excluded status — still being processed."""
        terminal = ",".join(f"'{s}'" for s in TERMINAL_STATUSES)
        sql = f"SELECT * FROM records WHERE status NOT IN ({terminal})"
        rows = self._conn.execute(sql).fetchall()
        return [_row_to_record(r) for r in rows]

    def get_training_pool(self) -> list[ManifestRecord]:
        rows = self._conn.execute(
            "SELECT * FROM records WHERE status IN ('training_pool', 'audited')"
        ).fetchall()
        return [_row_to_record(r) for r in rows]

    def get_all_records_with_critique(self) -> list[ManifestRecord]:
        """All records with any non-null critique_output, any status.

        Populated by s01_5_uicrit_join.py, which runs right after fetch
        (before dedup/quality/safety/etc.), so matched records are still
        at status "fetched" — none of the status-scoped query methods
        (training_pool, heldout, ...) would find them at that point in the
        pipeline. This is a direct, unfiltered scan for "has
        critique_output at all", which is a rare enough condition
        (UICrit-scale, not corpus-scale) that a plain WHERE clause is
        appropriate rather than needing a dedicated index. Used by
        s12_model_data_export.py to build the planner's RAG corpus.
        """
        rows = self._conn.execute(
            "SELECT * FROM records WHERE critique_output_json IS NOT NULL"
        ).fetchall()
        return [_row_to_record(r) for r in rows]

    def get_heldout(self) -> list[ManifestRecord]:
        return self.query_by_status("heldout")

    def get_excluded_pending_review(self) -> list[ManifestRecord]:
        return self.query_by_status("excluded_pending_review")

    def iter_records_by_status(
        self, status: str, batch_size: int = 1000
    ) -> Iterator[list[ManifestRecord]]:
        """Yield batches of records with a given status for memory-efficient iteration."""
        offset = 0
        while True:
            rows = self._conn.execute(
                "SELECT * FROM records WHERE status = ? LIMIT ? OFFSET ?",
                (status, batch_size, offset),
            ).fetchall()
            if not rows:
                break
            yield [_row_to_record(r) for r in rows]
            offset += batch_size

    def count_by_status(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) as cnt FROM records GROUP BY status"
        ).fetchall()
        return {r["status"]: r["cnt"] for r in rows}

    def total_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) as cnt FROM records").fetchone()
        return row["cnt"] if row else 0

    def check_hash_exists(self, sha256: str) -> str | None:
        """Check if a content hash already exists. Returns record ID if found."""
        row = self._conn.execute(
            "SELECT id FROM records WHERE content_hash_sha256 = ? LIMIT 1",
            (sha256,),
        ).fetchone()
        return row["id"] if row else None

    def check_hashes_exist(self, hashes: list[str]) -> dict[str, str]:
        """Check multiple content hashes in batch.

        Returns mapping {hash: earliest_canonical_record_id} of existing non-duplicate records.
        """
        if not hashes:
            return {}

        unique_hashes = list(dict.fromkeys(h for h in hashes if h))
        result: dict[str, str] = {}
        chunk_size = 500

        for i in range(0, len(unique_hashes), chunk_size):
            batch = unique_hashes[i : i + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"""SELECT id, content_hash_sha256
                    FROM records
                    WHERE content_hash_sha256 IN ({placeholders})
                      AND status NOT IN (
                          'fetched',
                          'excluded_duplicate',
                          'excluded_low_quality',
                          'excluded_unsafe',
                          'excluded_failed',
                          'excluded_pending_review',
                          'excluded_license_unverified'
                      )
                    ORDER BY CASE WHEN status = 'training_pool' THEN 1
                                  WHEN status = 'deduped' THEN 2
                                  ELSE 3 END, rowid ASC""",
                batch,
            ).fetchall()
            for r in rows:
                h = r["content_hash_sha256"]
                if h not in result:
                    result[h] = r["id"]

        return result

    def split_into_chunks(self, chunk_size: int) -> list[list[str]]:
        """Split all active (non-terminal) record IDs into chunks for processing."""
        terminal = ",".join(f"'{s}'" for s in TERMINAL_STATUSES)
        rows = self._conn.execute(
            f"SELECT id FROM records WHERE status NOT IN ({terminal}) ORDER BY rowid"
        ).fetchall()
        ids = [r["id"] for r in rows]
        return [ids[i : i + chunk_size] for i in range(0, len(ids), chunk_size)]

    def get_records_by_ids(self, record_ids: list[str]) -> list[ManifestRecord]:
        if not record_ids:
            return []
        by_id: dict[str, ManifestRecord] = {}
        chunk_size = 900
        for i in range(0, len(record_ids), chunk_size):
            batch = record_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT * FROM records WHERE id IN ({placeholders})", batch
            ).fetchall()
            for r in rows:
                rec = _row_to_record(r)
                by_id[rec.id] = rec
        return [by_id[rid] for rid in record_ids if rid in by_id]

    def filter_active_ids(self, record_ids: list[str]) -> list[str]:
        """Ultra-fast ID filter that checks status directly in SQLite without instantiating records."""
        if not record_ids:
            return []
        active_ids: list[str] = []
        term_placeholders = ",".join("?" for _ in TERMINAL_STATUSES)
        term_list = list(TERMINAL_STATUSES)
        chunk_size = 800
        for i in range(0, len(record_ids), chunk_size):
            batch = record_ids[i : i + chunk_size]
            id_placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT id FROM records WHERE id IN ({id_placeholders}) AND status NOT IN ({term_placeholders})",
                batch + term_list,
            ).fetchall()
            active_ids.extend(r["id"] for r in rows)
        return active_ids

    def get_borderline_ids(self, record_ids: list[str]) -> list[str]:
        """Fast SQL ID filter for records needing Tier-2 escalation without full record instantiation."""
        if not record_ids:
            return []
        borderline_ids: list[str] = []
        chunk_size = 800
        for i in range(0, len(record_ids), chunk_size):
            batch = record_ids[i : i + chunk_size]
            id_placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT id FROM records WHERE id IN ({id_placeholders}) AND (safety_tier = 'borderline' OR status = 'excluded_pending_review')",
                batch,
            ).fetchall()
            borderline_ids.extend(r["id"] for r in rows)
        return borderline_ids

    def get_ids_by_status(self, status: str) -> list[str]:
        """Fast projection returning all record IDs with a specific status using index."""
        rows = self._conn.execute(
            "SELECT id FROM records WHERE status = ?", (status,)
        ).fetchall()
        return [r["id"] for r in rows]

    def get_aspect_ratios(self, record_ids: list[str]) -> dict[str, float]:
        """Fetch {record_id: width / height} in bulk for records with valid dimensions."""
        if not record_ids:
            return {}
        out: dict[str, float] = {}
        chunk_size = 900
        for i in range(0, len(record_ids), chunk_size):
            batch = record_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"""SELECT id, image_width, image_height
                    FROM records
                    WHERE id IN ({placeholders})
                      AND COALESCE(image_width, 0) > 0
                      AND COALESCE(image_height, 0) > 0""",
                batch,
            ).fetchall()
            for r in rows:
                out[r["id"]] = float(r["image_width"]) / float(r["image_height"])
        return out

    # ── Dataset Versions ──────────────────────────────────────────────────

    def create_dataset_version(
        self, version_id: str, notes: str | None = None
    ) -> None:
        now = _now_iso()
        count = self.total_count()
        with self._transaction() as cur:
            cur.execute(
                """INSERT INTO dataset_versions (version_id, created_at, record_count, notes)
                   VALUES (?, ?, ?, ?)""",
                (version_id, now, count, notes),
            )
        log.info("dataset_version_created", version=version_id, records=count)

    def get_latest_version(self) -> str | None:
        row = self._conn.execute(
            "SELECT version_id FROM dataset_versions ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return row["version_id"] if row else None

    # ── Stats ─────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Return comprehensive pipeline statistics."""
        status_counts = self.count_by_status()
        total = self.total_count()
        latest_version = self.get_latest_version()

        # Storage stats
        row = self._conn.execute(
            "SELECT SUM(file_size_bytes) as total_bytes FROM records"
        ).fetchone()
        total_bytes = row["total_bytes"] or 0

        return {
            "total_records": total,
            "status_counts": status_counts,
            "total_raw_bytes": total_bytes,
            "total_raw_gb": round(total_bytes / 1e9, 2),
            "latest_version": latest_version,
            "training_pool_count": status_counts.get("training_pool", 0) + status_counts.get("audited", 0),
            "heldout_count": status_counts.get("heldout", 0),
            "excluded_count": sum(
                v for k, v in status_counts.items() if k.startswith("excluded_")
            ),
        }
