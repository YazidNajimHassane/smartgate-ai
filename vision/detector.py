from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO


class PlateDetector:
    def __init__(self, model_path: str = "models/plate_detector_v1.pt",
                 conf: float = 0.5):
        self.model = YOLO(model_path)
        self.conf = conf

    def detect(self, image: np.ndarray) -> tuple[np.ndarray | None, float, object]:
        result = self.model(image, conf=self.conf, verbose=False)[0]
        if len(result.boxes) == 0:
            return None, 0.0, result

        best = max(result.boxes, key=lambda b: float(b.conf[0]))
        x1, y1, x2, y2 = map(int, best.xyxy[0])
        crop = image[y1:y2, x1:x2]
        return crop, float(best.conf[0]), result


def sharpness(img: np.ndarray) -> float:
    return cv2.Laplacian(img, cv2.CV_64F).var()