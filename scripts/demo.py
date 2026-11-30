from __future__ import annotations

import sys
from datetime import datetime, timezone

import cv2

from db.database import get_connection, init_db
from logic.alerts import evaluate_entry, evaluate_exit
from logic.matching import find_matching_passage, has_paid, is_flagged
from vision.detector import PlateDetector
from vision.reader import PlateReader


def read_plate(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    detector = PlateDetector()
    reader = PlateReader()
    crop, plate_conf, _ = detector.detect(img)
    if crop is None:
        return None, 0.0, 0.0
    text, char_conf, _ = reader.read(crop)
    return text, plate_conf, char_conf


def main():
    if len(sys.argv) < 3:
        print("Usage: python -m scripts.demo <entry|exit> <image>")
        sys.exit(1)

    mode, image_path = sys.argv[1], sys.argv[2]
    init_db()

    text, plate_conf, char_conf = read_plate(image_path)
    if text is None:
        print("No plate detected.")
        return

    print(f"Plate read : {text}")
    print(f"Detection  : {plate_conf:.2f}  |  Characters: {char_conf:.2f}")

    flagged = is_flagged(text)
    now = datetime.now(timezone.utc).isoformat()

    if mode == "entry":
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO passages (plate, confidence, entry_time, camera_id) VALUES (?, ?, ?, ?)",
                (text, char_conf, now, "cam_entrance"),
            )
        alert_id = evaluate_entry(text, char_conf, flagged)
        print(f"Flagged    : {flagged}")
        print(f"Alert      : {alert_id if alert_id else 'none'}")

    elif mode == "exit":
        match = find_matching_passage(text)
        paid = has_paid(text)
        with get_connection() as conn:
            if match:
                conn.execute(
                    "UPDATE passages SET exit_time = ? WHERE id = ?",
                    (now, match["id"]),
                )
        alert_id = evaluate_exit(text, char_conf, match, flagged, paid)
        print(f"Matched entry : {match['plate'] if match else 'NONE'}")
        print(f"Paid          : {paid}")
        print(f"Flagged       : {flagged}")
        print(f"Alert         : {alert_id if alert_id else 'none'}")
    else:
        print("Mode must be 'entry' or 'exit'.")


if __name__ == "__main__":
    main()
