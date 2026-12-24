"""Nihai ölçüm: test + 8 bozulma koşulu.  python -m src.classical.evaluate
Modeller train.py'de seçildikten SONRA çalıştır; test sonucuna bakıp ayar değiştirme."""
import argparse

import numpy as np
import pandas as pd

from . import common as C
from .predict import predict_batch, predict_classical, selected


def models():
    s = selected()
    return {"classical_svm": ("svm", "svm"), "classical_rf": ("rf", "rf"),
            "classical_best": (s["gender"], s["age"])}


def predict_df(model, fam, images, df, feats):
    g, p, a = predict_batch(images, *fam, feats=feats)
    return pd.DataFrame({"img_id": df.img_id.values, "model": model, "age_true": df.age.values,
                         "age_pred": a, "gender_true": df.gender.values, "gender_pred": g,
                         "gender_prob": p})[C.PRED_COLS]


def breakdown(pred, meta, experiment):
    """meta yalnızca img_id + raporlama sütunlarını içerir (race okunmaz)."""
    full = pred.merge(meta, on="img_id", how="left", validate="one_to_one")
    rows = [dict(model=pred.model.iloc[0], deney=experiment, kirilim="genel", grup="hepsi",
                 **C.metrics(full))]
    for col in ("status", "align_method", "age_group", "brightness_group", "contrast_group"):
        if col in full:
            for grp, part in full.groupby(col):
                rows.append(dict(model=pred.model.iloc[0], deney=experiment, kirilim=col,
                                 grup=grp, **C.metrics(part)))
    return rows


def add_meta(df):
    keep = [c for c in ("img_id", "status", "align_method", "age_group") if c in df]
    meta = df[keep]
    light = C.ROOT / "outputs" / "lighting_strata.csv"
    if light.is_file():
        l = pd.read_csv(light)[["img_id", "brightness_group", "contrast_group"]]
        meta = meta.merge(l, on="img_id", how="left")
        if meta.brightness_group.isna().any():
            print(f"UYARI: {meta.brightness_group.isna().sum()} test görüntüsü ışık CSV'sinde yok")
    else:
        print("UYARI: lighting_strata.csv yok; ışık kırılımı atlandı")
    if "age_group" not in meta:
        print("UYARI: df'te age_group yok; yaş grubu kırılımı atlandı")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-robust", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    if selected().get("quick"):
        print("UYARI: modeller --quick ile eğitildi; bu sonuçları raporlama.")

    X, df = C.load("test")
    _, df_all = C.load("test", only_aligned=False)
    meta = add_meta(df)
    rows, feats = [], {}
    for name, fam in models().items():
        pred = predict_df(name, fam, X, df, feats)
        pred.to_csv(C.PRED / f"{name}_test.csv", index=False)
        rows += breakdown(pred, meta, "aligned")
        C.save_confusion(pred, f"{name}_test")

    # Ayrı deney: hizasız test örnekleri (eğitimde yoklar)
    Xu, du = C.load("test", only_aligned=False)
    mask = (~du.img_id.isin(df.img_id)).values
    if mask.any():
        du = du[mask].reset_index(drop=True)
        ufeats = {}
        for name, fam in models().items():
            pred = predict_df(name, fam, Xu[mask], du, ufeats)
            pred.to_csv(C.PRED / f"{name}_test_hizasiz.csv", index=False)
            rows += breakdown(pred, add_meta(du), "ayri_hizasiz")
    # PROTOKOL md.2: ortak benchmark alt kümesi (test ∩ aligned)
    bench_ids = pd.read_csv(C.ROOT / "data" / "splits" / "benchmark_subset.csv").img_id
    for name, fam in models().items():
        pred = pd.read_csv(C.PRED / f"{name}_test.csv")
        rows += breakdown(pred[pred.img_id.isin(bench_ids)], meta, "benchmark_subset")
    pd.DataFrame(rows).to_csv(C.RESULTS / "classical_test_metrics.csv", index=False)

    n_rows = [dict(split="test", kirilim="genel", grup="aligned", n=len(df)),
              dict(split="test", kirilim="genel", grup="tum_ok", n=len(df_all))]
    if "age_group" in df_all:
        tot, al = df_all.age_group.value_counts(), df.age_group.value_counts()
        n_rows += [dict(split="test", kirilim="age_group", grup=g, n=int(al.get(g, 0)), n_tum=int(n))
                   for g, n in tot.items()]
    pd.DataFrame(n_rows).to_csv(C.RESULTS / "classical_n_report_test.csv", index=False)

    # Tahmin süresi: tek görüntü, predict_classical ile uçtan uca
    sample = [p for p in (C.find_png(C.MASTER, i) for i in df.img_id[df.img_id.isin(bench_ids)]) if p]
    if sample:
        imgs = [C.read_rgb(p) for p in sample]
        predict_classical(imgs[0])  # model yükleme süresi ölçüme girmesin
        b = C.bench()
        timer = b.StageTimer()
        with b.PeakMem() as mem:
            for im in imgs:
                with timer.stage("predict_classical"):
                    predict_classical(im)
        C.save_run("classical_best_inference",
                   dict(stages=timer.summary(), n=len(imgs), peak_ram_mb=mem.peak))

    if not args.skip_robust:
        robust(df)


def robust(test_df):
    base = C.robust_dir()
    ids = pd.read_csv(C.ROOT / "data" / "splits" / "robust_subset.csv").img_id
    # Yalnızca test + aligned kesişimi
    sub = test_df[test_df.img_id.isin(ids)].reset_index(drop=True)
    print(f"Robust: alt küme {len(ids)} görüntü, test∩aligned {len(sub)}")
    if sub.empty:
        print("UYARI: kesişim boş; robust atlandı")
        return
    rows = []
    for cond in C.CONDITIONS:
        images, keep = [], []
        for i, img_id in enumerate(sub.img_id):
            p = C.find_png(base / cond, img_id)
            if p is not None:
                images.append(C.to_rgb128(C.read_rgb(p)))
                keep.append(i)
        if len(keep) < len(sub):
            print(f"UYARI: {cond}: {len(sub) - len(keep)} dosya eksik")
        if not keep:
            continue
        d, feats = sub.iloc[keep], {}
        for name, fam in models().items():
            pred = predict_df(name, fam, np.stack(images), d, feats)
            pred.to_csv(C.PRED / f"{name}_robust_{cond}.csv", index=False)
            rows.append(dict(model=name, kosul=cond, **C.metrics(pred)))
            C.save_confusion(pred, f"{name}_robust_{cond}")
    pd.DataFrame(rows).to_csv(C.RESULTS / "classical_robust_metrics.csv", index=False)


if __name__ == "__main__":
    main()
