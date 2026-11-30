from __future__ import annotations

from db.database import get_connection


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def find_matching_passage(plate: str, max_distance: int = 1):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, plate, entry_time FROM passages WHERE exit_time IS NULL"
        ).fetchall()
    for row in rows:
        if edit_distance(row["plate"], plate) <= max_distance:
            return dict(row)
    return None


def is_flagged(plate: str, max_distance: int = 1) -> bool:
    with get_connection() as conn:
        rows = conn.execute("SELECT plate FROM flagged_plates").fetchall()
    return any(edit_distance(r["plate"], plate) <= max_distance for r in rows)


def has_paid(plate: str, max_distance: int = 1) -> bool:
    with get_connection() as conn:
        rows = conn.execute("SELECT plate FROM payments").fetchall()
    return any(edit_distance(r["plate"], plate) <= max_distance for r in rows)
