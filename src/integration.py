"""Shared image preparation and model adapters for the Streamlit demo."""
from __future__ import annotations

import cv2
import numpy as np


class FacePipeline:
    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face = cv2.CascadeClassifier(cascade_path)
        if self.face.empty():
            raise RuntimeError("OpenCV yüz algılama cascade dosyası yüklenemedi.")
        self.eyes = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    def prepare(self, rgb: np.ndarray):
        """Return a 192x192 RGB face crop using Haar eye alignment when possible."""
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("RGB uint8 biçiminde bir görüntü bekleniyor.")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        scale = min(1.0, 1000 / max(h, w))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        boxes = self.face.detectMultiScale(small, scaleFactor=1.1, minNeighbors=6,
                                           minSize=(max(40, int(.05 * min(small.shape))),) * 2)
        if len(boxes) == 0:
            raise ValueError("Yüz bulunamadı. Daha önden ve net bir görüntü deneyin.")
        sx, sy, sw, sh = max(boxes, key=lambda b: b[2] * b[3])
        x, y, fw, fh = [int(round(v / scale)) for v in (sx, sy, sw, sh)]
        x, y = max(0, x), max(0, y)
        fw, fh = min(fw, w - x), min(fh, h - y)

        # Eye cascade on the upper face; if reliable left/right eyes are absent, use a square crop.
        ey0, ey1 = y + int(.15 * fh), min(h, y + int(.62 * fh))
        eye_boxes = self.eyes.detectMultiScale(gray[ey0:ey1, x:x + fw], 1.1, 5,
                                               minSize=(max(fw // 10, 8),) * 2) if not self.eyes.empty() else []
        lefts, rights = [], []
        for ex, ey, ew, eh in eye_boxes:
            center = (x + ex + ew / 2, ey0 + ey + eh / 2)
            (lefts if center[0] < x + fw / 2 else rights).append((center, ew))
        aligned = False
        if lefts and rights:
            le = max(lefts, key=lambda p: p[1])[0]
            re = max(rights, key=lambda p: p[1])[0]
            distance = np.hypot(re[0] - le[0], re[1] - le[1])
            angle = np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))
            if .25 * fw < distance < .60 * fw and abs(angle) <= 25:
                # Match the repository template: eyes at 35%/65% width and 38% height.
                target_dist = .30 * 192
                factor = target_dist / distance
                center = ((le[0] + re[0]) / 2, (le[1] + re[1]) / 2)
                matrix = cv2.getRotationMatrix2D(center, angle, factor)
                matrix[0, 2] += 96 - center[0]
                matrix[1, 2] += .38 * 192 - center[1]
                face = cv2.warpAffine(bgr, matrix, (192, 192), flags=cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_REFLECT)
                aligned = True
        if not aligned:
            side = 1.5 * max(fw, fh)
            cx, cy = x + fw / 2, y + fh / 2
            x1, y1 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
            x2, y2 = min(w, int(cx + side / 2)), min(h, int(cy + side / 2))
            face = cv2.resize(bgr[y1:y2, x1:x2], (192, 192), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(face, cv2.COLOR_BGR2RGB), (x, y, fw, fh), "haar_eyes" if aligned else "kare_kirpma"

    @staticmethod
    def predict_classical(rgb192: np.ndarray) -> dict:
        """Call the repository's selected HOG/LBP model bundle."""
        try:
            from src.classical.predict import predict_classical
        except ImportError as exc:
            raise RuntimeError("Klasik model modülü bulunamadı; depo dosyalarının eksiksiz yüklendiğini ve src/classical/predict.py dosyasının mevcut olduğunu kontrol edin.") from exc
        return predict_classical(rgb192)

    @staticmethod
    def predict_deepface(rgb: np.ndarray) -> dict:
        try:
            from deepface import DeepFace
        except ImportError as exc:
            raise RuntimeError("DeepFace kurulu değil. `pip install deepface` komutuyla opsiyonel backend'i kurun.") from exc
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        result = DeepFace.analyze(img_path=bgr, actions=["age", "gender"],
                                  detector_backend="opencv", enforce_detection=True, silent=True)
        if isinstance(result, list):
            result = result[0]
        return {key: result.get(key) for key in ("age", "gender", "dominant_gender", "region")}


def quality_summary(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    return {"Parlaklık ortalaması": round(float(gray.mean()), 2),
            "Kontrast (std)": round(float(gray.std()), 2),
            "Netlik (Laplacian varyansı)": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)}


def robustness_variants(rgb: np.ndarray):
    """Deterministic, labeled perturbations for a small consistency check."""
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    yield "Orijinal", rgb.copy()
    for name, alpha, beta in (("Karanlık", 1.0, -45), ("Parlak", 1.0, 45),
                              ("Düşük kontrast", .65, 35)):
        # convertScaleAbs takes the absolute value, which turns dark pixels
        # back into bright pixels after a negative brightness offset.
        adjusted = bgr.astype(np.float32) * alpha + beta
        out = np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)
        yield name, cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    blurred = cv2.GaussianBlur(bgr, (9, 9), 2.0)
    yield "Bulanık", cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 25])
    if ok:
        yield "Düşük JPEG kalitesi", cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = bgr.shape[:2]
    for name, degrees in (("Açı -15°", -15), ("Açı +15°", 15)):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
        out = cv2.warpAffine(bgr, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        yield name, cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
