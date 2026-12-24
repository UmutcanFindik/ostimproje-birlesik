"""İrem için tahmin fonksiyonu.

    from src.classical.predict import predict_classical
    predict_classical(img_rgb_uint8_192) -> {"gender": 0/1, "gender_prob": float, "age": float}

gender_prob = P(gender == 1).
"""
import json
from functools import lru_cache

import joblib
import numpy as np

from . import common as C


@lru_cache(maxsize=None)
def load_bundle(family: str, task: str) -> dict:
    return joblib.load(C.MODELS / f"classical_{family}_{task}.joblib")


@lru_cache(maxsize=1)
def selected() -> dict:
    return json.loads((C.MODELS / "selected.json").read_text(encoding="utf-8"))


def predict_batch(images, gender_family, age_family, feats=None):
    """images: (N,128,128,3) RGB uint8. -> (gender, P(gender=1), age)"""
    feats = {} if feats is None else feats
    g, a = load_bundle(gender_family, "gender"), load_bundle(age_family, "age")
    for b in (g, a):
        if b["clahe"] not in feats:
            feats[b["clahe"]] = C.extract_many(images, b["clahe"])
    pipe = g["pipeline"]
    proba = pipe.predict_proba(feats[g["clahe"]])
    p1 = proba[:, list(pipe.classes_).index(1)]
    gender = (p1 >= 0.5).astype(int)
    age = np.clip(a["pipeline"].predict(feats[a["clahe"]]), 0, None)
    return gender, p1, age


def predict_classical(img_rgb_uint8_192: np.ndarray) -> dict:
    img = np.asarray(img_rgb_uint8_192)
    if img.shape != (192, 192, 3) or img.dtype != np.uint8:
        raise ValueError(f"(192,192,3) uint8 RGB bekleniyor: {img.shape} {img.dtype}")
    s = selected()
    g, p, a = predict_batch([C.to_rgb128(img)], s["gender"], s["age"])
    return dict(gender=int(g[0]), gender_prob=float(p[0]), age=float(a[0]))
