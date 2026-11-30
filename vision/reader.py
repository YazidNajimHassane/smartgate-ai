from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO

IGNORED_CLASSES = {"18"}

CLASS_TO_CHAR = {
    "10": "أ", "11": "ب", "12": "و", "13": "د", "14": "هـ",
    "15": "W", "17": "ش", "19": "ج", "20": "M",
}

TARGET_WIDTH = 640


class PlateReader:
    def __init__(self, model_path: str = "models/char_detector_ma_v1.pt",
                 conf: float = 0.25):
        self.model = YOLO(model_path)
        self.conf = conf

    def read(self, plate_img: np.ndarray) -> tuple[str, float, object]:
        h, w = plate_img.shape[:2]
        scale = TARGET_WIDTH / w
        resized = cv2.resize(plate_img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)

        result = self.model(resized, conf=self.conf, verbose=False)[0]

        chars: list[tuple[float, str, float]] = []
        for box in result.boxes:
            cls_name = result.names[int(box.cls[0])]
            if cls_name in IGNORED_CLASSES:
                continue

            x1, _, x2, _ = box.xyxy[0].tolist()
            x_center = (x1 + x2) / 2
            char = CLASS_TO_CHAR.get(cls_name, cls_name)
            chars.append((x_center, char, float(box.conf[0])))

        chars.sort(key=lambda t: t[0])

        text = "".join(c for _, c, _ in chars)
        mean_conf = (sum(c for _, _, c in chars) / len(chars)) if chars else 0.0
        return text, mean_conf, result