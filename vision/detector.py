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
        
        # On calcule 10% de la largeur et hauteur de la plaque pour l'agrandir
        w_box = x2 - x1
        h_box = y2 - y1
        pad_x = int(w_box * 0.10)
        pad_y = int(h_box * 0.15)

        h, w = image.shape[:2]
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)

        crop = image[y1:y2, x1:x2]
        return crop, float(best.conf[0]), result


def sharpness(img: np.ndarray) -> float:
    return cv2.Laplacian(img, cv2.CV_64F).var()