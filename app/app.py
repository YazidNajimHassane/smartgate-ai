from __future__ import annotations

from datetime import datetime, timezone

from flask import Flask, jsonify, render_template

from db.database import get_connection, init_db
from logic.matching import find_matching_passage, has_paid, is_flagged

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/vehicles")
def api_vehicles():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, plate, entry_time, camera_id FROM passages WHERE exit_time IS NULL ORDER BY entry_time DESC"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/history")
def api_history():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, plate, entry_time, exit_time, camera_id FROM passages WHERE exit_time IS NOT NULL ORDER BY exit_time DESC LIMIT 50"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/alerts")
def api_alerts():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, alert_type, plate, created_at, status FROM alerts ORDER BY created_at DESC LIMIT 50"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/stats")
def api_stats():
    with get_connection() as conn:
        present = conn.execute(
            "SELECT COUNT(*) FROM passages WHERE exit_time IS NULL"
        ).fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        open_alerts = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE status = 'open'"
        ).fetchone()[0]
        paid = conn.execute("SELECT COUNT(*) FROM payments").fetchone()[0]
    return jsonify({
        "present": present,
        "total_passages": total,
        "open_alerts": open_alerts,
        "payments": paid,
    })


if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
