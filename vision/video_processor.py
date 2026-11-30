from __future__ import annotations

import cv2
import numpy as np

from vision.detector import PlateDetector, sharpness
from vision.reader import PlateReader

FRAME_SKIP = 3
MIN_PLATE_AREA = 1500
MAX_FRAMES_WITHOUT_DETECTION = 15
READ_CONF_THRESHOLD = 0.4


def process_video(video_path: str, mode: str) -> list[dict]:
    detector = PlateDetector()
    reader = PlateReader()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    events: list[dict] = []
    current_best = None
    frames_without = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_SKIP != 0:
            frame_idx += 1
            continue

        crop, plate_conf, _ = detector.detect(frame)

        if crop is not None and crop.size > 0:
            h, w = crop.shape[:2]
            area = h * w
            if area >= MIN_PLATE_AREA:
                score = sharpness(crop) * area
                if current_best is None or score > current_best["score"]:
                    current_best = {
                        "crop": crop.copy(),
                        "score": score,
                        "frame_idx": frame_idx,
                        "timestamp": frame_idx / fps,
                        "plate_conf": plate_conf,
                    }
                frames_without = 0
        else:
            frames_without += 1
            if frames_without >= MAX_FRAMES_WITHOUT_DETECTION and current_best is not None:
                event = _finalize_vehicle(current_best, reader, mode, fps)
                if event:
                    events.append(event)
                current_best = None
                frames_without = 0

        frame_idx += 1

    if current_best is not None:
        event = _finalize_vehicle(current_best, reader, mode, fps)
        if event:
            events.append(event)

    cap.release()
    return events


def _finalize_vehicle(best: dict, reader: PlateReader, mode: str, fps: float):
    text, char_conf, _ = reader.read(best["crop"])
    if not text or char_conf < READ_CONF_THRESHOLD:
        return None
    return {
        "plate": text,
        "confidence": round(char_conf, 3),
        "plate_detection_conf": round(best["plate_conf"], 3),
        "mode": mode,
        "timestamp_seconds": round(best["timestamp"], 2),
    }
