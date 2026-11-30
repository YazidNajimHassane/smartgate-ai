from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO

TARGET_WIDTH = 640
CONF_THRESHOLD = 0.25
IOU_DUPLICATE = 0.3
EU_CONF_BONUS_REQUIRED = 0.6

MODELS_CONFIG = [
    {
        "path": "models/char_detector_ma_v1.pt",
        "ignored": {"18"},
        "class_map": {
            "10": "أ", "11": "ب", "12": "و", "13": "د", "14": "هـ",
            "15": "W", "17": "ش", "19": "ج", "20": "M",
        },
        "primary": True,
    },
]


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
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class PlateReader:
    def __init__(self, conf: float = CONF_THRESHOLD):
        self.conf = conf
        self.models = []
        for cfg in MODELS_CONFIG:
            self.models.append({
                "model": YOLO(cfg["path"]),
                "ignored": cfg["ignored"],
                "class_map": cfg["class_map"],
                "primary": cfg["primary"],
            })

    def read(self, plate_img: np.ndarray) -> tuple[str, float, object]:
        h, w = plate_img.shape[:2]
        if w == 0:
            return "", 0.0, None

        scale = TARGET_WIDTH / w
        resized = cv2.resize(plate_img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)

        primary_chars = []
        secondary_chars = []

        for m in self.models:
            result = m["model"](resized, conf=self.conf, verbose=False)[0]
            target = primary_chars if m["primary"] else secondary_chars
            for box in result.boxes:
                cls_name = result.names[int(box.cls[0])]
                if cls_name in m["ignored"]:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                char = m["class_map"].get(cls_name, cls_name)
                target.append({
                    "bbox": (x1, y1, x2, y2),
                    "x_center": (x1 + x2) / 2,
                    "char": char,
                    "conf": float(box.conf[0]),
                })

        kept = list(primary_chars)

        for ch in secondary_chars:
            if ch["conf"] < EU_CONF_BONUS_REQUIRED:
                continue
            overlaps = False
            for k in kept:
                if _iou(ch["bbox"], k["bbox"]) > IOU_DUPLICATE:
                    overlaps = True
                    break
            if not overlaps:
                kept.append(ch)

        kept.sort(key=lambda c: c["x_center"])

        text = "".join(c["char"] for c in kept)
        mean_conf = (sum(c["conf"] for c in kept) / len(kept)) if kept else 0.0
        return text, mean_conf, None
