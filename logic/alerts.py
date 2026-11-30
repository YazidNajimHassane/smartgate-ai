from __future__ import annotations

from datetime import datetime, timezone
from db.database import get_connection


def create_alert(alert_type: str, plate: str | None = None) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO alerts (alert_type, plate, created_at, status) VALUES (?, ?, ?, 'open')",
            (alert_type, plate, now),
        )
        return cur.lastrowid


def evaluate_exit(plate: str, char_confidence: float, matched_passage: dict | None,
                  flagged: bool, paid: bool) -> int:
    if char_confidence < 0.7:
        return create_alert("unreadable_plate", plate)

    if matched_passage is None:
        return create_alert("entry_exit_mismatch", plate)

    if flagged:
        return create_alert("flagged_plate", plate)

    if not paid:
        return create_alert("payment_unconfirmed", plate)

    return 0


def evaluate_entry(plate: str, char_confidence: float, flagged: bool) -> int:
    if char_confidence < 0.7:
        return create_alert("unreadable_plate", plate)

    if flagged:
        return create_alert("flagged_plate", plate)

    return 0
