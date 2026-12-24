"""Göz şablonu eşleştirme deneyi (192 px).  python -m src.classical.template_matching
Arama tüm görüntüde yapılır; hata = bulunan merkez ile beklenen göz konumu arası piksel."""
import cv2
import numpy as np
import pandas as pd

from . import common as C

EYES = {"eye_left.png": (67, 73), "eye_right.png": (125, 73)}
THRESHOLDS = (5, 10)  # px; bizim seçimimiz


def match(gray, tpl):
    res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return (x + tpl.shape[1] / 2, y + tpl.shape[0] / 2), score


def run(grays, ids, tpls, condition):
    rows = []
    for img_id, g in zip(ids, grays):
        for name, exp in EYES.items():
            (cx, cy), score = match(g, tpls[name])
            rows.append(dict(img_id=img_id, kosul=condition, goz=name[:-4], x=cx, y=cy,
                             skor=score, hata_px=float(np.hypot(cx - exp[0], cy - exp[1]))))
    return rows


def main():
    C.ensure_dirs()
    tpls = {n: cv2.cvtColor(C.read_rgb(C.ASSETS / n), cv2.COLOR_RGB2GRAY) for n in EYES}
    X, df = C.load("test", size=192, grayscale=True)
    rows = run(X, df.img_id, tpls, "test_aligned")
    try:
        base = C.robust_dir()
        for cond in C.CONDITIONS:
            pairs = [(i, C.find_png(base / cond, i)) for i in df.img_id]
            pairs = [(i, p) for i, p in pairs if p]
            grays = [cv2.cvtColor(C.read_rgb(p), cv2.COLOR_RGB2GRAY) for _, p in pairs]
            rows += run(grays, [i for i, _ in pairs], tpls, f"robust_{cond}")
    except FileNotFoundError as e:
        print("UYARI:", e)
    det = pd.DataFrame(rows)
    det.to_csv(C.RESULTS / "classical_template_detay.csv", index=False)
    g = det.groupby(["kosul", "goz"])
    out = g.agg(n=("hata_px", "size"), ort_hata_px=("hata_px", "mean"),
                medyan_hata_px=("hata_px", "median"), ort_skor=("skor", "mean"))
    for t in THRESHOLDS:
        out[f"basari_{t}px"] = g.hata_px.apply(lambda s, t=t: (s <= t).mean())
    out.reset_index().to_csv(C.RESULTS / "classical_template.csv", index=False)
    print(out)


if __name__ == "__main__":
    main()
