from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO

TARGET_WIDTH = 640
CONF_THRESHOLD = 0.15

MA_IGNORED = {"18"}
MA_MAP = {
    "10": "أ", "11": "ب", "12": "و", "13": "د", "14": "هـ",
    "15": "W", "16": "?", "17": "ش", "18": "?", "19": "ج", "20": "M",
}

EU_IGNORED = {"16", "38", "39"}
INVALID_CHARS = {"?", "undefined", "EUR"}

class PlateReader:
    def __init__(self, conf: float = CONF_THRESHOLD):
        self.conf = conf
        self.model_ma = YOLO("models/char_detector_ma_v1.pt")
        self.model_eu = YOLO("models/char_detector_v1.pt")

    def _detect_chars(self, model, resized, ignored, class_map):
        result = model(resized, conf=self.conf, verbose=False)[0]
        chars = []
        w_img = resized.shape[1]
        
        for box in result.boxes:
            cls_name = result.names[int(box.cls[0])]
            if cls_name in ignored:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            if x1 < 10 or x2 > (w_img - 10):
                continue
                
            char = class_map.get(cls_name, cls_name)
            chars.append({
                "x_center": (x1 + x2) / 2,
                "y_center": (y1 + y2) / 2,
                "char": char,
                "conf": float(box.conf[0]),
            })
        return chars

    def _group_by_lines(self, chars, plate_height):
        if not chars: return []
        chars.sort(key=lambda c: c["y_center"])
        lines = []
        current_line = [chars[0]]
        y_threshold = plate_height * 0.3
        
        for c in chars[1:]:
            if abs(c["y_center"] - current_line[-1]["y_center"]) > y_threshold:
                lines.append(current_line)
                current_line = [c]
            else:
                current_line.append(c)
        lines.append(current_line)
        
        for line in lines:
            line.sort(key=lambda c: c["x_center"])
        return lines

    def _score(self, chars):
        if not chars:
            return 0.0, "", 0.0
        text = "".join(c["char"] for c in chars)
        mean_conf = sum(c["conf"] for c in chars) / len(chars)
        
        invalid = sum(1 for c in chars if c["char"] in INVALID_CHARS)
        penalty = 1.0 - (invalid / len(chars)) if len(chars) > 0 else 0.0
        
        has_arabic = any(c["char"] in ["أ", "ب", "و", "د", "هـ", "ش", "ج"] for c in chars)
        has_latin = any(c["char"].isalpha() and c["char"] not in ["I"] for c in chars)
        
        score = mean_conf * penalty
        if has_arabic:
            score *= 1.5
        elif has_latin:
            score *= 1.5
        else:
            score *= 0.9
            
        return score, text, mean_conf

    def _clean_text(self, text):
        if not text:
            return text
        
        text = text.strip("I|- ")
        text = text.replace("I", "").replace("i", "").replace("l", "")
        
        if len(text) == 7 and text.isdigit():
            text = text[:5] + "أ" + text[5:]
            
        if len(text) == 8 and text.isdigit() and text[5] == '1':
            text = text[:5] + "أ" + text[6:]
            
        return text

    def read(self, plate_img: np.ndarray) -> tuple[str, float, dict]:
        h, w = plate_img.shape[:2]
        if w == 0 or h == 0:
            return "", 0.0, {}

        scale = TARGET_WIDTH / w
        resized = cv2.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        new_h = resized.shape[0]

        chars_ma = self._detect_chars(self.model_ma, resized, MA_IGNORED, MA_MAP)
        chars_eu = self._detect_chars(self.model_eu, resized, EU_IGNORED, {})

        lines_ma = self._group_by_lines(chars_ma, new_h)
        lines_eu = self._group_by_lines(chars_eu, new_h)

        flat_ma = [c for line in lines_ma for c in line]
        flat_eu = [c for line in lines_eu for c in line]

        score_ma, text_ma, conf_ma = self._score(flat_ma)
        score_eu, text_eu, conf_eu = self._score(flat_eu)

        text_ma = "".join(c["char"] for line in lines_ma for c in line)
        text_eu = "".join(c["char"] for line in lines_eu for c in line)

        text_ma = self._clean_text(text_ma)
        text_eu = self._clean_text(text_eu)

        details = {
            "ma": {"text": text_ma, "score": round(score_ma, 3), "conf": round(conf_ma, 3)},
            "eu": {"text": text_eu, "score": round(score_eu, 3), "conf": round(conf_eu, 3)},
        }

        if not text_ma and not text_eu:
            return "", 0.0, details

        if text_ma == text_eu:
            details["consensus"] = True
            details["winner"] = "both"
            return text_ma, min(1.0, conf_ma + 0.05), details

        details["consensus"] = False
        if score_ma >= score_eu:
            details["winner"] = "ma"
            return text_ma, conf_ma, details
        else:
            details["winner"] = "eu"
            return text_eu, conf_eu, details