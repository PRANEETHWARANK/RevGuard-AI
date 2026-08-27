"""
RevGuard AI - Audit Trail System
Provides structured, immutable, timestamped logging of every pipeline transition
into both SQLite database and JSON Lines format for compliance, debugging, and dashboarding.
"""

import os
import json
import sqlite3
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

@dataclass
class AuditEvent:
    transaction_id: str
    stage: str
    timestamp: str
    details: Dict[str, Any]
    reasoning: str
    id: Optional[int] = None

class AuditLogger:
    def __init__(self, db_path: str = "data/audit_trail.db", jsonl_path: str = "data/audit_trail.jsonl"):
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    reasoning TEXT NOT NULL
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_txn_id ON audit_events (transaction_id)")
            conn.commit()

    def log(self, transaction_id: str, stage: str, details: Dict[str, Any], reasoning: str) -> AuditEvent:
        now_iso = datetime.now(timezone.utc).isoformat()
        details_json = json.dumps(details, default=str)
        
        # 1. Write to SQLite
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO audit_events (transaction_id, timestamp, stage, details_json, reasoning)
                VALUES (?, ?, ?, ?, ?)
            """, (transaction_id, now_iso, stage, details_json, reasoning))
            event_id = cursor.lastrowid
            conn.commit()

        event = AuditEvent(
            id=event_id,
            transaction_id=transaction_id,
            stage=stage,
            timestamp=now_iso,
            details=details,
            reasoning=reasoning
        )

        # 2. Append to JSON Lines
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event)) + "\n")

        return event

    def get_case_history(self, transaction_id: str) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, transaction_id, timestamp, stage, details_json, reasoning
                FROM audit_events
                WHERE transaction_id = ?
                ORDER BY id ASC
            """, (transaction_id,))
            rows = cursor.fetchall()
            
            history = []
            for row in rows:
                history.append({
                    "id": row["id"],
                    "transaction_id": row["transaction_id"],
                    "timestamp": row["timestamp"],
                    "stage": row["stage"],
                    "details": json.loads(row["details_json"]),
                    "reasoning": row["reasoning"]
                })
            return history

    def get_all_records_summary(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT transaction_id, COUNT(*) as event_count, 
                       MIN(timestamp) as first_event, MAX(timestamp) as last_event
                FROM audit_events
                GROUP BY transaction_id
            """)
            return [dict(r) for r in cursor.fetchall()]

    def reset_logs(self):
        """Clears audit database and jsonl file for fresh runs."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM audit_events")
            conn.commit()
        if os.path.exists(self.jsonl_path):
            with open(self.jsonl_path, "w", encoding="utf-8") as f:
                f.write("")

# Global default logger singleton
_default_logger = None

def get_audit_logger() -> AuditLogger:
    global _default_logger
    if _default_logger is None:
        _default_logger = AuditLogger()
    return _default_logger
