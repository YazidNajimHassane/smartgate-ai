from __future__ import annotations

from datetime import datetime, timedelta, timezone

from db.database import get_connection, init_db

now = datetime.now(timezone.utc)

VEHICLES = [
    ("27549أ34", "cam_entrance", 2),
    ("12345ب67", "cam_entrance", 1),
    ("99887و12", "cam_entrance", 5),
    ("55667د89", "cam_entrance", 0),
]

HISTORY = [
    ("11223ج45", 6, 2),
    ("77889هـ01", 8, 3),
]

FLAGGED = [
    ("99887و12", "vol signalé"),
]

PAYMENTS = [
    ("27549أ34", 20.0),
    ("12345ب67", 15.0),
    ("11223ج45", 10.0),
]


def iso(dt):
    return dt.isoformat()


def main():
    init_db()
    with get_connection() as conn:
        for plate, cam, hours_ago in VEHICLES:
            entry = now - timedelta(hours=hours_ago)
            conn.execute(
                "INSERT INTO passages (plate, confidence, entry_time, camera_id) VALUES (?, ?, ?, ?)",
                (plate, 0.93, iso(entry), cam),
            )
        for plate, in_h, out_h in HISTORY:
            entry = now - timedelta(hours=in_h)
            exit_ = now - timedelta(hours=out_h)
            conn.execute(
                "INSERT INTO passages (plate, confidence, entry_time, exit_time, camera_id) VALUES (?, ?, ?, ?, ?)",
                (plate, 0.91, iso(entry), iso(exit_), "cam_entrance"),
            )
        for plate, reason in FLAGGED:
            conn.execute(
                "INSERT OR IGNORE INTO flagged_plates (plate, reason) VALUES (?, ?)",
                (plate, reason),
            )
        for plate, amount in PAYMENTS:
            conn.execute(
                "INSERT INTO payments (plate, amount, paid_at) VALUES (?, ?, ?)",
                (plate, amount, iso(now)),
            )
    print("Seed done.")


if __name__ == "__main__":
    main()
