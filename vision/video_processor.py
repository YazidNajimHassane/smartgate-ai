from __future__ import annotations
import cv2
from vision.detector import PlateDetector, sharpness
from vision.reader import PlateReader

FRAME_SKIP = 3
MIN_PLATE_AREA = 1500
MAX_FRAMES_WITHOUT_DETECTION = 30 
READ_CONF_THRESHOLD = 0.50
MIN_PLATE_LENGTH = 5
IOU_THRESHOLD = 0.2
MAX_ACTIVE_VEHICLES = 5

def _iou(box_a, box_b) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    union = (xa2 - xa1)*(ya2 - ya1) + (xb2 - xb1)*(yb2 - yb1) - inter
    return inter / union if union > 0 else 0.0

def process_video(video_path: str, mode: str) -> list[dict]:
    detector = PlateDetector()
    reader = PlateReader()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    active, finished, frame_idx = [], [], 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        if frame_idx % FRAME_SKIP != 0:
            frame_idx += 1
            continue

        result = detector.model(frame, conf=0.35, verbose=False)[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            if w * h < MIN_PLATE_AREA: continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0: continue
            detections.append({
                "bbox": (x1, y1, x2, y2), "crop": crop.copy(),
                "area": w * h, "plate_conf": float(box.conf[0]), "sharp": sharpness(crop)
            })

        matched_active = set()
        for det in detections:
            best_idx, best_iou = None, 0.0
            for i, veh in enumerate(active):
                if i in matched_active: continue
                iou = _iou(veh["bbox"], det["bbox"])
                if iou > best_iou: best_iou, best_idx = iou, i

            if best_iou >= IOU_THRESHOLD and best_idx is not None:
                veh = active[best_idx]
                matched_active.add(best_idx)
                veh["bbox"] = det["bbox"]
                veh["frames_without"] = 0
                score = det["sharp"] * det["area"]
                if score > veh["score"]:
                    veh.update({"crop": det["crop"], "score": score, "plate_conf": det["plate_conf"], "timestamp": frame_idx / fps})
            else:
                if len(active) - len(matched_active) < MAX_ACTIVE_VEHICLES:
                    active.append({
                        "bbox": det["bbox"], "crop": det["crop"], "score": det["sharp"] * det["area"],
                        "plate_conf": det["plate_conf"], "timestamp": frame_idx / fps, "frames_without": 0
                    })

        still_active = []
        for i, veh in enumerate(active):
            if i not in matched_active: veh["frames_without"] += 1
            if veh["frames_without"] >= MAX_FRAMES_WITHOUT_DETECTION: finished.append(veh)
            else: still_active.append(veh)
        active = still_active
        frame_idx += 1

    for veh in active: finished.append(veh)
    cap.release()

    events = []
    for veh in finished:
        text, char_conf, details = reader.read(veh["crop"])
        if not text or char_conf < READ_CONF_THRESHOLD or len(text) < MIN_PLATE_LENGTH:
            continue
        print(f"[reader] {text} | winner={details.get('winner', '?')} | consensus={details.get('consensus', False)} | ma={details.get('ma')} | eu={details.get('eu')}")
        events.append({
            "plate": text,
            "confidence": round(char_conf, 3),
            "mode": mode,
            "model_winner": details.get("winner", "?"),
            "consensus": details.get("consensus", False),
            "timestamp_seconds": round(veh["timestamp"], 2),
        })

    events.sort(key=lambda e: e["timestamp_seconds"])
    return events