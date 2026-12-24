"""Eğitim ve model seçimi (yalnızca train/val).

  python -m src.classical.train                 # tam ızgara
  python -m src.classical.train --quick         # hızlı duman testi (rapora KOYMA)
"""
import argparse
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR, LinearSVC

from . import common as C


def features(split, clahe):
    X, df = C.load(split)  # rgb128 önbelleği
    return C.extract_many(X, clahe), df


def make_pipe(fset, estimator, n_pca, cache):
    start, stop = C.FEATURE_SETS[fset]
    steps = [("select", C.SliceFeatures(start, stop)), ("scaler", StandardScaler())]
    if n_pca:
        steps.append(("pca", PCA(n_components=n_pca, svd_solver="randomized", random_state=C.SEED)))
    steps.append(("model", estimator))
    return Pipeline(steps, memory=cache)


def candidates(quick):
    """(aile, görev, parametre etiketi, PCA boyutu, estimator)"""
    s = C.SEED
    out = []
    for c in [1.0] if quick else [0.01, 0.1, 1.0]:
        out.append(("svm", "gender", f"linear C={c}", 200,
                    LinearSVC(C=c, dual="auto", max_iter=5000, random_state=s)))
    for c in [1.0] if quick else [1.0, 10.0]:
        out.append(("svm", "gender", f"rbf C={c}", 200, SVC(C=c, gamma="scale", cache_size=1000)))
        out.append(("svm", "age", f"svr-rbf C={c * 10}", 200,
                    SVR(C=c * 10, gamma="scale", epsilon=1.0, cache_size=1000)))
    for leaf in [3] if quick else [1, 3]:
        trees = 50 if quick else 300
        out.append(("rf", "gender", f"trees={trees} leaf={leaf}", 200,
                    RandomForestClassifier(trees, min_samples_leaf=leaf, n_jobs=-1, random_state=s)))
    for leaf in [3] if quick else [3, 10]:
        trees = 50 if quick else 200
        out.append(("rf", "age", f"trees={trees} leaf={leaf}", 200,
                    RandomForestRegressor(trees, min_samples_leaf=leaf, max_features=0.33,
                                          n_jobs=-1, random_state=s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    cache = tempfile.mkdtemp(prefix="skcache_")

    rows, best, n_report = [], {}, []
    for clahe in (False, True):
        with C.measure() as m:
            Ftr, dtr = features("train", clahe)
            Fva, dva = features("val", clahe)
        C.save_run(f"classical_features_clahe{int(clahe)}",
                    dict(seconds=m.seconds, peak_ram_mb=m.peak_mb, n=len(dtr) + len(dva)))
        if not clahe:
            for split, df in (("train", dtr), ("val", dva)):
                n_report.append(dict(split=split, kirilim="genel", grup="hepsi", n=len(df)))
                if "age_group" in df:
                    n_report += [dict(split=split, kirilim="age_group", grup=g, n=n)
                                 for g, n in df.age_group.value_counts().items()]
        npca = min(200, len(dtr) // 2)

        for fset in C.FEATURE_SETS:
            for family, task, label, pca_dim, est in candidates(args.quick):
                col = "gender" if task == "gender" else "age"
                pipe = make_pipe(fset, est, min(pca_dim, npca), cache)
                with C.measure() as m:
                    pipe.fit(Ftr, dtr[col].values)
                pred = pipe.predict(Fva)
                row = dict(family=family, task=task, features=fset, clahe=clahe, params=label,
                           n_train=len(dtr), n_val=len(dva), train_seconds=round(m.seconds, 2))
                if task == "gender":
                    row["val_f1_macro"] = f1_score(dva[col], pred, average="macro")
                    row["val_accuracy"] = accuracy_score(dva[col], pred)
                    score = row["val_f1_macro"]
                else:
                    row["val_mae"] = mean_absolute_error(dva[col], pred)
                    row["val_pm5"] = float((np.abs(dva[col] - pred) <= 5).mean())
                    score = -row["val_mae"]
                rows.append(row)
                print(row, flush=True)
                pd.DataFrame(rows).to_csv(C.RESULTS / "classical_val_selection.csv", index=False)
                key = (family, task)
                if key not in best or score > best[key]["score"]:
                    best[key] = dict(score=score, fset=fset, clahe=clahe, params=label,
                                     pipe=pipe, pca=min(pca_dim, npca))

    # Seçilen ayarları son kez train'e oturt (SVM için olasılık kalibrasyonu train içi CV ile)
    feats = {}
    for (family, task), b in best.items():
        if b["clahe"] not in feats:
            feats[b["clahe"]] = features("train", b["clahe"])
        Ftr, dtr = feats[b["clahe"]]
        est = b["pipe"].named_steps["model"]
        if family == "svm" and task == "gender":
            est = CalibratedClassifierCV(est, method="sigmoid", cv=3)
        pipe = make_pipe(b["fset"], est, b["pca"], None)
        with C.measure() as m:
            pipe.fit(Ftr, dtr["gender" if task == "gender" else "age"].values)
        name = f"classical_{family}_{task}"
        joblib.dump({"pipeline": pipe, "clahe": b["clahe"], "features": b["fset"],
                     "params": b["params"]}, C.MODELS / f"{name}.joblib", compress=3)
        C.save_run(f"{name}_train", dict(train_seconds=m.seconds, peak_ram_mb=m.peak_mb,
                                          n_train=len(dtr), features=b["fset"],
                                          clahe=b["clahe"], params=b["params"]))

    selected = {t: max((f for f in ("svm", "rf")), key=lambda f: best[(f, t)]["score"])
                for t in ("gender", "age")}
    selected["quick"] = args.quick
    (C.MODELS / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    pd.DataFrame(n_report).to_csv(C.RESULTS / "classical_n_report_train_val.csv", index=False)
    shutil.rmtree(cache, ignore_errors=True)
    print("Seçim (val):", selected)


if __name__ == "__main__":
    main()
