from __future__ import annotations

import os
import tempfile
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request

from db.database import get_connection, init_db
from logic.alerts import evaluate_entry, evaluate_exit
from logic.matching import find_matching_passage, has_paid, is_flagged
from vision.video_processor import process_video

app = Flask(__name__)
UPLOAD_DIR = "/tmp/smartgate_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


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


@app.route("/api/upload-video", methods=["POST"])
def api_upload_video():
    if "video" not in request.files:
        return jsonify({"error": "no file"}), 400

    mode = request.form.get("mode", "entry")
    if mode not in ("entry", "exit"):
        return jsonify({"error": "mode must be entry or exit"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "empty filename"}), 400

    ext = os.path.splitext(file.filename)[1] or ".mp4"
    fd, path = tempfile.mkstemp(suffix=ext, dir=UPLOAD_DIR)
    os.close(fd)
    file.save(path)

    try:
        events = process_video(path, mode)
    except Exception as e:
        os.remove(path)
        return jsonify({"error": str(e)}), 500

    os.remove(path)

    saved = []
    for ev in events:
        plate = ev["plate"]
        conf = ev["confidence"]
        flagged = is_flagged(plate)
        now = datetime.now(timezone.utc).isoformat()

        if mode == "entry":
            with get_connection() as conn:
                conn.execute(
                    "INSERT INTO passages (plate, confidence, entry_time, camera_id) VALUES (?, ?, ?, ?)",
                    (plate, conf, now, "cam_entrance"),
                )
            alert_id = evaluate_entry(plate, conf, flagged)
            saved.append({
                "plate": plate,
                "mode": "entry",
                "confidence": conf,
                "flagged": flagged,
                "alert_id": alert_id,
            })
        else:
            match = find_matching_passage(plate)
            paid = has_paid(plate)
            with get_connection() as conn:
                if match:
                    conn.execute(
                        "UPDATE passages SET exit_time = ? WHERE id = ?",
                        (now, match["id"]),
                    )
            alert_id = evaluate_exit(plate, conf, match, flagged, paid)
            saved.append({
                "plate": plate,
                "mode": "exit",
                "confidence": conf,
                "matched": match["plate"] if match else None,
                "paid": paid,
                "flagged": flagged,
                "alert_id": alert_id,
            })

    return jsonify({"events": saved, "count": len(saved)})


if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
