"""Eğitimden önce veri kontrolü:  python -m src.classical.check_data"""
import numpy as np

from . import common as C


def main():
    nested = C.MASTER / "master192"
    if nested.is_dir():
        raise SystemExit(f"İç içe klasör var, düzelt: {nested}")
    ids = {}
    for split in ("train", "val", "test"):
        X, df = C.load(split, only_aligned=False)
        Xa, dfa = C.load(split, only_aligned=True)
        ids[split] = set(df.img_id)
        print(f"{split}: N={len(df)}  aligned N={len(dfa)}  X={Xa.shape} {Xa.dtype}")
        print("   sütunlar:", list(df.columns))
        # Önbellek (eğitim) ile master->128 (tahmin fonksiyonu) tutarlılığı
        diffs = []
        for i in np.linspace(0, len(dfa) - 1, min(20, len(dfa))).astype(int):
            p = C.find_png(C.MASTER, dfa.img_id[i])
            if p is None:
                raise SystemExit(f"Master PNG yok: {dfa.img_id[i]}")
            diffs.append(np.abs(C.to_rgb128(C.read_rgb(p)).astype(int) - Xa[i].astype(int)).mean())
        print(f"   önbellek ile master->128 ort. mutlak fark: {np.mean(diffs):.2f}")
        if np.mean(diffs) > 2:
            raise SystemExit("Fark büyük: data/cache eski olabilir, Drive'dan yeniden indir.")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not ids[a] & ids[b], f"{a}/{b} kesişiyor!"
    print("Split kesişimi: 0")


if __name__ == "__main__":
    main()
