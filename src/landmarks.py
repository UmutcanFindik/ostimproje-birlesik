"""Optional MediaPipe face landmarks and normalized geometry measurements.

Measurements are for image-processing stability experiments only. They are not
used to infer identity, ethnicity, race, or any personal attribute.
"""
from __future__ import annotations

import numpy as np


def measure_face(rgb: np.ndarray) -> dict:
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("Landmark deneyi için `pip install mediapipe` gerekir.") from exc
    mesh_api = getattr(getattr(mp, "solutions", None), "face_mesh", None)
    if mesh_api is None:
        raise RuntimeError("Bu MediaPipe sürümünde solutions.face_mesh yok; mediapipe 0.10.x kurun.")
    h, w = rgb.shape[:2]
    with mesh_api.FaceMesh(static_image_mode=True, max_num_faces=1,
                           refine_landmarks=True, min_detection_confidence=.5) as mesh:
        result = mesh.process(rgb)
    if not result.multi_face_landmarks:
        raise ValueError("Landmark bulunamadı.")
    pts = np.array([(p.x * w, p.y * h) for p in result.multi_face_landmarks[0].landmark], dtype=float)
    # MediaPipe face mesh indices: outer eye corners 33/263; face outline 10/152/234/454.
    eye_distance = np.linalg.norm(pts[33] - pts[263])
    face_width = np.linalg.norm(pts[234] - pts[454])
    face_height = np.linalg.norm(pts[10] - pts[152])
    diagonal = float(np.hypot(w, h))
    return {"gözler_arası_px": round(float(eye_distance), 2),
            "gözler_arası_görüntü_köşegeni_oranı": round(float(eye_distance / diagonal), 5),
            "yüz_genişliği_px": round(float(face_width), 2),
            "yüz_yüksekliği_px": round(float(face_height), 2),
            "yüz_en_boy_oranı": round(float(face_width / max(face_height, 1e-8)), 4)}
