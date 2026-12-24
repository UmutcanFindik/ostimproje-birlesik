"""Ortak yardımcılar: yollar, öznitelikler, veri yükleme, metrikler."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, precision_score, recall_score)

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "data" / "assets"
MASTER = ROOT / "data" / "processed" / "master192"
MODELS = ROOT / "models" / "classical"
PRED = ROOT / "outputs" / "predictions"
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"
BENCH = ROOT / "outputs" / "benchmarks"

SEED = 42
CONDITIONS = ["orijinal", "karanlik", "asiri_parlak", "dusuk_kontrast",
              "bulanik", "gurultulu", "dusuk_jpeg", "yan_golge"]
PRED_COLS = ["img_id", "model", "age_true", "age_pred",
             "gender_true", "gender_pred", "gender_prob"]

N_HOG, N_LBP = 8100, 640  # LBP: 8x8 hücre x 10 'uniform' kutu
FEATURE_SETS = {"hog": (0, N_HOG), "lbp": (N_HOG, N_HOG + N_LBP),
                "hoglbp": (0, N_HOG + N_LBP)}


def setup_path():
    """data_loader ve bench 'from config import ...' kullandığı için src/ de path'te olmalı."""
    for d in (ROOT, ROOT / "src"):
        if str(d) not in sys.path:
            sys.path.append(str(d))


def age_to_group(ages):
    """Sürekli yaş tahminini config.py'deki yaş gruplarına çevirir."""
    setup_path()
    from config import AGE_BINS, AGE_LABELS
    a = np.clip(np.rint(np.asarray(ages, dtype=float)), 0, AGE_BINS[-1])
    return pd.cut(a, AGE_BINS, labels=AGE_LABELS, include_lowest=True).astype(str)


def ensure_dirs():
    for d in (MODELS, PRED, RESULTS, FIGURES, BENCH):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- öznitelikler
def preprocess(rgb128: np.ndarray, clahe: bool = False) -> np.ndarray:
    """PROTOKOL.md sırası: boyut -> CLAHE (isteğe bağlı) -> gri.
    data_loader._prep ile aynı işlem (LAB L kanalında CLAHE, clip=2.0, 8x8)."""
    if rgb128.shape != (128, 128, 3) or rgb128.dtype != np.uint8:
        raise ValueError(f"(128,128,3) uint8 bekleniyor: {rgb128.shape} {rgb128.dtype}")
    if clahe:
        l, a, b = cv2.split(cv2.cvtColor(rgb128, cv2.COLOR_RGB2LAB))
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        rgb128 = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
    return cv2.cvtColor(rgb128, cv2.COLOR_RGB2GRAY)


def to_rgb128(rgb192: np.ndarray) -> np.ndarray:
    return cv2.resize(rgb192, (128, 128), interpolation=cv2.INTER_AREA)


def extract_one(rgb128: np.ndarray, clahe: bool = False) -> np.ndarray:
    gray128 = preprocess(rgb128, clahe)
    h = hog(gray128, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    lbp = local_binary_pattern(gray128, P=8, R=1, method="uniform")
    hists = []
    for r in range(0, 128, 16):
        for c in range(0, 128, 16):
            cnt = np.bincount(lbp[r:r + 16, c:c + 16].astype(int).ravel(), minlength=10)
            hists.append(cnt / cnt.sum())
    return np.concatenate([h, *hists]).astype(np.float32)


def extract_many(images, clahe: bool = False) -> np.ndarray:
    out = np.empty((len(images), N_HOG + N_LBP), dtype=np.float32)
    for i, img in enumerate(images):
        out[i] = extract_one(np.asarray(img), clahe)
    return out


class SliceFeatures(BaseEstimator, TransformerMixin):
    """Pipeline içinde öznitelik grubunu (hog / lbp / hoglbp) seçer."""

    def __init__(self, start=0, stop=N_HOG + N_LBP):
        self.start = start
        self.stop = stop

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        return X[:, self.start:self.stop]


# ---------------------------------------------------------------- veri
def load(split: str, size=128, grayscale=False, only_aligned=True):
    setup_path()
    from src.data_loader import load_split  # Arda'nın dondurulmuş yükleyicisi
    X, df = load_split(split, size=size, grayscale=grayscale, only_aligned=only_aligned)
    df = df.reset_index(drop=True)
    missing = {"img_id", "gender", "age"} - set(df.columns)
    if missing:
        raise KeyError(f"load_split df'inde sütun eksik: {missing}. Var olanlar: {list(df.columns)}")
    if len(X) != len(df):
        raise ValueError("Görüntü ve satır sayısı uyuşmuyor")
    return X, df


def find_png(folder: Path, img_id) -> Path | None:
    for name in (f"{img_id}.png", f"{Path(str(img_id)).stem}.png", str(img_id)):
        p = folder / name
        if p.is_file():
            return p
    return None


def read_rgb(path: Path) -> np.ndarray:
    # np.fromfile: Windows'ta Türkçe karakterli yollar için
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Okunamadı: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def robust_dir() -> Path:
    """config.ROBUST_DIR data/processed/test_robust; brifing data/test_robust diyor: ikisine de bak."""
    for d in (ROOT / "data" / "processed" / "test_robust", ROOT / "data" / "test_robust"):
        if (d / "orijinal").is_dir():
            return d
    raise FileNotFoundError("test_robust bulunamadı (data/test_robust veya data/processed/test_robust)")


# ---------------------------------------------------------------- metrikler
def metrics(df: pd.DataFrame) -> dict:
    yt, yp = df.gender_true.astype(int), df.gender_pred.astype(int)
    err = np.abs(df.age_true - df.age_pred)
    return dict(
        n=len(df),
        accuracy=accuracy_score(yt, yp),
        precision=precision_score(yt, yp, pos_label=1, zero_division=0),
        recall=recall_score(yt, yp, pos_label=1, zero_division=0),
        f1=f1_score(yt, yp, pos_label=1, zero_division=0),
        f1_macro=f1_score(yt, yp, average="macro", zero_division=0),
        mae=mean_absolute_error(df.age_true, df.age_pred),
        acc_pm5=float((err <= 5).mean()),
        age_group_acc=float((age_to_group(df.age_true) == age_to_group(df.age_pred)).mean()),
    )


def save_confusion(df: pd.DataFrame, name: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(df.gender_true.astype(int), df.gender_pred.astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("Tahmin (gender)")
    ax.set_ylabel("Gerçek (gender)")
    ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / f"confusion_{name}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- performans
def bench():
    """Arda'nın src/bench.py modülü."""
    setup_path()
    from src import bench as module
    return module


@contextmanager
def measure():
    """Süre (StageTimer) + tepe RAM (PeakMem)."""
    b, res = bench(), SimpleNamespace()
    timer = b.StageTimer()
    with b.PeakMem() as mem:
        with timer.stage("run"):
            yield res
    res.seconds, res.peak_mb = timer.t["run"], mem.peak


def save_run(name: str, data: dict):
    bench().save_run(name, data)
