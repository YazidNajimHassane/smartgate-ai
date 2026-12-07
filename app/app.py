from __future__ import annotations
import os, tempfile
from datetime import datetime, timezone
from flask import Flask, jsonify, render_template, request
from db.database import get_connection, init_db
from logic.alerts import evaluate_entry, evaluate_exit
from logic.matching import find_matching_passage, has_paid, is_flagged, edit_distance
from vision.video_processor import process_video

def is_similar(p1, p2):
    """Vérifie si deux plaques sont probablement la même voiture"""
    if p1 in p2 or p2 in p1: return True
    if len(p1) > 3 and len(p2) > 3:
        if edit_distance(p1, p2) <= max(2, len(p1) // 3):
            return True
    return False

app = Flask(__name__)
UPLOAD_DIR = "/tmp/smartgate_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/stats")
def api_stats():
    with get_connection() as conn:
        present = conn.execute("SELECT COUNT(*) FROM passages WHERE exit_time IS NULL").fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        alerts = conn.execute("SELECT COUNT(*) FROM alerts WHERE status = 'open'").fetchone()[0]
        paid = conn.execute("SELECT COUNT(*) FROM payments").fetchone()[0]
    return jsonify({"present": present, "total": total, "alerts": alerts, "paid": paid})

@app.route("/api/vehicles")
def api_vehicles():
    with get_connection() as conn:
        rows = conn.execute("SELECT plate, entry_time, camera_id FROM passages WHERE exit_time IS NULL ORDER BY entry_time DESC").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/history")
def api_history():
    with get_connection() as conn:
        rows = conn.execute("SELECT plate, entry_time, exit_time FROM passages WHERE exit_time IS NOT NULL ORDER BY exit_time DESC LIMIT 50").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/alerts")
def api_alerts():
    with get_connection() as conn:
        rows = conn.execute("SELECT alert_type, plate, created_at FROM alerts ORDER BY created_at DESC LIMIT 50").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/upload-video", methods=["POST"])
def api_upload_video():
    if "video" not in request.files: return jsonify({"error": "no file"}), 400
    mode = request.form.get("mode", "entry")
    file = request.files["video"]
    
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

    # 1. Déduplication intelligente (fusionne W1771 et MW1771TX)
    unique_events = []
    for ev in events:
        found = False
        for u_ev in unique_events:
            if is_similar(ev["plate"], u_ev["plate"]):
                # Si la nouvelle est plus longue, on remplace l'ancienne
                if len(ev["plate"]) > len(u_ev["plate"]):
                    u_ev["plate"] = ev["plate"]
                    u_ev["confidence"] = ev["confidence"]
                found = True
                break
        if not found:
            unique_events.append(ev)

    # 2. Sauvegarde en base de données
    saved = []
    for ev in unique_events:
        plate, conf = ev["plate"], ev["confidence"]
        flagged, now = is_flagged(plate), datetime.now(timezone.utc).isoformat()

        if mode == "entry":
            with get_connection() as conn:
                # Vérifier si la voiture n'est pas déjà garée
                if conn.execute("SELECT id FROM passages WHERE plate = ? AND exit_time IS NULL", (plate,)).fetchone():
                    continue
                conn.execute("INSERT INTO passages (plate, confidence, entry_time, camera_id) VALUES (?, ?, ?, ?)", (plate, conf, now, "cam_entrance"))
            
            evaluate_entry(plate, conf, flagged)
            saved.append({"plate": plate, "conf": conf, "status": "Entrée OK", "flagged": flagged})
            
        else: # mode == "exit"
            match = find_matching_passage(plate)
            if not match: 
                continue # Si la voiture n'est pas trouvée dans le parking, on ignore
                
            paid = has_paid(plate)
            with get_connection() as conn:
                conn.execute("UPDATE passages SET exit_time = ? WHERE id = ?", (now, match["id"]))
            
            evaluate_exit(plate, conf, match, flagged, paid)
            saved.append({"plate": plate, "conf": conf, "status": "Sortie OK" if paid else "Sortie - Non Payé", "flagged": flagged})

    return jsonify({"events": saved, "count": len(saved)})

if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5005)