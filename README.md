```markdown
# UTKFace Yüz Analizi — Veri Hazırlama Hattı, Klasik Deneyler ve Benchmark

Bu depo (`ostimproje`), **UTKFace (In-the-Wild)** veri kümesi için yeniden üretilebilir ön işleme hattını, tabakalı veri ayrımını (`train/val/test`), ortak veri yükleyiciyi, şablon/maske varlıklarını, klasik görüntü işleme ablasyon deneylerini (`6a`, `6b`, `Protokol B`), doğal ışık katmanlarını ve çoklu işlem ölçekleme ölçümlerini içerir.

- **Sürüm / Etiketler:** `v1.0-data` (hat, ayrım, loader, önbellek, `test_robust`) · `v1.1-data` (şablonlar ve dondurulmuş hat)
- **Hazırlayan:** [UmutcanFindik](https://github.com/UmutcanFindik)

---

## 1. Hızlı Kurulum ve Veri Paketi

Büyük veri dosyaları (`.zip`, `data/processed/`, `data/cache/`) `.gitignore` kapsamında olduğu için GitHub'da yer almaz. Tüm paketleri Google Drive üzerinden indirebilirsin:

- **Google Drive Veri Paketi:** https://drive.google.com/drive/folders/1Fdiw1KgCYF7m_DgOmrMSoK4FyZ7bmG9P?usp=sharing

İndirdiğin arşivleri proje kök dizininde ilgili klasörlere çıkar:

| Arşiv | Hedef Klasör | Açıklama |
| :--- | :--- | :--- |
| `master192.zip` | `data/processed/master192/` | 192×192 kayıpsız PNG ana görüntüler |
| `cache.zip` | `data/cache/` | 6 adet `.npy` önbellek dosyası (`1,32 GB`) |
| `test_robust.zip` | `data/processed/test_robust/` | 500 görüntülük 8 bozulma koşullu sağlamlık testi |

---

## 2. Klasör Yapısı

```text
ostimproje/
├── data/
│   ├── assets/                 # Şablon ve istatistik dosyaları (train kaynaklı)
│   │   ├── mean_face.png
│   │   ├── eye_left.png
│   │   ├── eye_right.png
│   │   ├── mask_eyes.png
│   │   ├── mask_nose.png
│   │   ├── mask_mouth.png
│   │   ├── train_stats.json
│   │   └── lighting_thresholds.json
│   ├── cache/                  # Drive'dan gelir (.gitignore) — 1,32 GB
│   ├── processed/master192/    # Drive'dan gelir (.gitignore)
│   ├── splits/                 # train/val/test, benchmark ve robust CSV'leri
│   └── test_robust/            # Drive'dan gelir (.gitignore)
├── outputs/
│   ├── benchmarks/
│   │   └── preprocess_full.json
│   ├── iyilestirme_karsilastirma.csv
│   ├── gurultu_azaltma.csv
│   ├── lighting_strata.csv
│   └── scaling_ozet.csv
├── src/
│   ├── align.py
│   ├── assets.py
│   ├── bench_scaling.py
│   ├── data_loader.py
│   ├── enhance.py
│   ├── experiments.py
│   ├── lighting_strata.py
│   ├── preprocess.py
│   └── split_data.py
└── README.md

```

---

## 3. Veri Kümesi, Ön İşleme ve Ayrım Özeti

### Audit ve Ön İşleme (`preprocess.py`, `align.py`)

* **Kaynak:** UTKFace In-the-Wild (`part1`: 10.137 · `part2`: 10.719 · `part3`: 3.253)
* **Toplam ham dosya:** 24.106 (**23.770 geçerli**, 336 hatalı / `bad_files.csv`)
* **Master çıktı:** `192×192` kayıpsız PNG, hedef göz konumları `(67, 73)` ve `(125, 73)`.
* **İşlem dağılımı (23.770 geçerli görüntü):**

| Durum | Adet | Oran |
| --- | --- | --- |
| `ok_aligned` | 17.567 | %73,9 |
| `ok_unaligned` | 4.153 | %17,5 |
| `skipped_no_face` | 1.733 | %7,3 |
| `skipped_multi_face` | 317 | %1,3 |
| **Kullanılabilir toplam (`ok_*`)** | **21.720** | **%91,4** |

### Veri Ayrımı (`split_data.py`, `seed=42`)

* **Oran:** 70 / 15 / 15 tabakalı ayrım (kümeler arası kesişim: `0`)
* `train`: **15.204** · `val`: **3.258** · `test`: **3.258**
* **Denge:** `gender` dağılımı her üç kümede de `0.525 / 0.475`; `align_method=haar_eyes` ~`0.81`, `none` ~`0.19`.
* **Elenme gözlemi:** En yüksek elenme `0–12` yaş (~%16) ve `66+` yaş (~%12) gruplarında, en düşük `36–50` yaş (~%4,5) grubundadır; cinsiyetler arası belirgin yanlılık yoktur (~%8,2 vs ~%9,0).
* **Alt kümeler:** `benchmark_subset.csv` (1.000 görüntü), `robust_subset.csv` (500 görüntü).

---

## 4. Veri Yükleme ve İstatistikler

### `data/cache/` ve `train_stats.json`

* **Önbellek toplam boyut:** `1,32 GB (1.423.442.688 bayt)` — 6 adet `.npy` (`train/val/test` × `gray128/rgb128`).
* **`data/assets/train_stats.json`** (`128×128`, yalnızca `train` kümesinden hesaplanmıştır):
* `mean`: `[0.5567, 0.4481, 0.3937]`
* `std`: `[0.2806, 0.2564, 0.2546]`


* **`data/assets/lighting_thresholds.json`**:
* `brightness`: `[106.01, 133.41]`
* `contrast`: `[50.27, 61.82]`



### Örnek Kullanım (`load_split`)

```python
from src.data_loader import load_split

# HOG / landmark gibi hizalama gerektiren deneyler için:
X_train, y_train, meta_train = load_split("train", only_aligned=True)

```

### Şablon ve Maske Varlıkları (`data/assets/`, `src/assets.py`)

Yalnızca `train` kümesindeki `ok_aligned` görüntülerden üretilmiştir:

* `mean_face.png`, `eye_left.png`, `eye_right.png`
* `mask_eyes.png`, `mask_nose.png`, `mask_mouth.png`

---

## 5. Performans ve Çoklu İşlem (Scaling) Ölçümleri

### Tam Ön İşleme Koşusu (`outputs/benchmarks/preprocess_full.json`)

* **Donanım / Ortam:** Intel 6 çekirdek / 12 mantıksal işlemci, 15.8 GB RAM, Windows 11, Python 3.13.14, OpenCV 4.14.0
* **Ayar:** `workers=4`, `n=23.770` görüntü
* **Toplam süre:** `570,27 s` (~9 dk 30 sn) · **Hız:** `41,68 img/s` · **Tepe RAM:** `1.166,8 MB`
* **Aşama ortalamaları (ms/görüntü):** `t_read`: `7,21` · `t_face`: `71,19` · `t_eyes`: `10,87` · `t_warp`: `2,44` · `t_write`: `4,91`

### Ölçekleme Testi (`outputs/scaling_ozet.csv`)

1.000 görüntülük `benchmark_subset.csv` üzerinde yapılan test:

| Worker | Süre (s) | Hız (img/s) | Tepe RAM (MB) | Hızlanma (`speedup`) | Verimlilik (`efficiency`) |
| --- | --- | --- | --- | --- | --- |
| 1 | 64,53 | 15,50 | 383,0 | 1,00× | %100,0 |
| 2 | 40,49 | 24,70 | 610,1 | 1,59× | %79,7 |
| 4 | 22,02 | 45,42 | 1.087,9 | 2,93× | %73,3 |
| 6 | 16,43 | 60,85 | 1.516,6 | 3,93× | %65,4 |
| 12 | 12,24 | 81,72 | 2.846,6 | 5,27× | %43,9 |

* **Gözlem:** Fiziksel çekirdek sayısına (`6`) kadar ölçekleme verimlidir (`3,93×`, `%65,4`). `12` işçide hız `81,72 img/s`'ye çıksa da verimlilik `%43,9`'a düşer ve RAM kullanımı `2.846,6 MB`'a yükselir. Tam koşuda hız/bellek dengesi için `workers=4` kullanılmıştır.

---

## 6. Doğal Işık ve Kontrast Katmanları (`outputs/lighting_strata.csv`)

21.720 kullanılabilir (`ok_*`) görüntünün tamamı (`train`: 15.204, `val`: 3.258, `test`: 3.258) `lighting_thresholds.json` eşiklerine göre üçer dengeli katmana ayrılmıştır:

| Katman | Düşük (`dusuk`) | Orta (`orta`) | Yüksek (`yuksek`) |
| --- | --- | --- | --- |
| **Parlaklık (`brightness_group`)** | 7.301 | 7.154 | 7.265 |
| **Kontrast (`contrast_group`)** | 7.199 | 7.272 | 7.249 |

* **Sütunlar:** `img_id`, `split`, `brightness`, `contrast`, `brightness_group`, `contrast_group`.

---

## 7. Klasik Görüntü İşleme Deneyleri (`robust_subset.csv`, `n=500`)

### Deney 6a — Aydınlatma ve Kontrast İyileştirme

| Varyant | `face_found` | `aligned` | `entropy` | `contrast` | `ms` |
| --- | --- | --- | --- | --- | --- |
| `ham` | 1,000 | 0,804 | 7,14 | 59,94 | 69,43 |
| `gamma_0.6` | 0,996 | **0,822** | 7,01 | 52,94 | 61,91 |
| `HE` | 0,966 | 0,646 | 7,31 | 73,83 | 77,97 |
| `CLAHE_c1_g8` | 0,988 | 0,774 | 7,32 | 61,83 | 69,72 |
| `CLAHE_c4_g16` | 0,936 | 0,612 | 7,47 | 61,34 | 93,11 |

* *Çıkarım:* Master görüntüye dokunmamak doğru karardır; `CLAHE` için `clip/grid` arttıkça Haar hizalama oranı belirgin düşer.

### Deney 6b — Gürültü Azaltma

| Koşul + Filtre | `face_found` | `aligned` |
| --- | --- | --- |
| `gurultulu+yok` | 0,980 | 0,204 |
| `gurultulu+gaussian` | **0,990** | **0,710** |
| `gurultulu+median` | 0,988 | 0,700 |
| `gurultulu+bilateral` | 0,988 | 0,522 |
| `dusuk_jpeg+yok` | 0,990 | 0,710 |
| `dusuk_jpeg+gaussian` | **0,992** | **0,786** |
| `dusuk_jpeg+bilateral` | 0,992 | 0,746 |
| `dusuk_jpeg+median` | 0,994 | 0,730 |

### Protokol B — Bozulma Koşullarında CLAHE (Yok → Var)

| Koşul | `aligned` (CLAHE Yok → Var) | Değişim |
| --- | --- | --- |
| `orijinal` | %80,4 → %73,2 | -7,2 puan |
| `gurultulu` | %20,4 → %5,8 | -14,6 puan |
| `dusuk_jpeg` | %71,0 → %62,2 | -8,8 puan |
| `yan_golge` | %75,6 → %69,4 | -6,2 puan |
| `bulanik` | %81,0 → %75,8 | -5,2 puan |
| `asiri_parlak` | %74,4 → %71,0 | -3,4 puan |
| `karanlik` | %70,8 → %71,6 | +0,8 puan |

---

## 8. Önemli Notlar ve Sınırlamalar

* **CLAHE politikası:** Master görüntülere CLAHE uygulanmamıştır; ablasyon deneyleri için isteğe bağlı olarak loader aşamasında uygulanır.
* **Kaynak JPEG artıkları:** Master görüntüler kayıpsız PNG olarak kaydedilse de kaynak UTKFace dosyaları JPEG olduğu için kaynak sıkıştırma artıkları master'da korunur.
* **`ok_unaligned` kullanımı:** Hizalanmamış görüntüler HOG ve landmark tabanlı deneylerde `only_aligned=True` ile hariç tutulmalıdır.
* **`race` sütunu:** Yalnızca metadata amaçlıdır; model girdisi veya hedefi olarak kullanılmaz.

```

```
## 9.Klasik Makine Öğrenmesi Deneyleri

### 9.1. Yöntem

Bu çalışmada yüz görüntülerinden cinsiyet sınıflandırması ve yaş tahmini yapmak amacıyla klasik makine öğrenmesi yöntemleri kullanılmıştır.

Kullanılan özellik çıkarım yöntemleri:

- **HOG (Histogram of Oriented Gradients):** Görüntüdeki kenar ve gradyan bilgilerini çıkarır.
- **LBP (Local Binary Patterns):** Yerel doku özelliklerini temsil eder.
- **HOG + LBP:** İki özellik yönteminin birlikte kullanılması.

Kullanılan modeller:

- Support Vector Machine (SVM)
- Random Forest (RF)

Cinsiyet tahmini bir sınıflandırma problemi, yaş tahmini ise regresyon problemi olarak ele alınmıştır.

Özellik ölçekleme ve PCA işlemleri yalnızca eğitim verisi üzerinde öğrenilmiştir. Model seçimi doğrulama (validation) kümesiyle yapılmış, nihai performans test kümesinde ölçülmüştür.

Deneylerde hizalanmış yüz görüntüleri kullanılmıştır. CLAHE ön işleminin etkisi ayrıca karşılaştırılmıştır.

### 9.2. Test Sonuçları

Hizalanmış test kümesinde toplam 2619 görüntü değerlendirilmiştir.

| Model | Cinsiyet Accuracy | Cinsiyet F1 | Yaş MAE (yıl) | ±5 Yıl Doğruluğu |
|---|---:|---:|---:|---:|
| SVM | 91.03% | 0.9072 | 7.09 | 47.77% |
| Random Forest | 85.34% | 0.8483 | 9.73 | 36.27% |

Sonuçlara göre SVM modeli hem cinsiyet sınıflandırmasında hem de yaş tahmininde Random Forest modelinden daha iyi performans göstermiştir.

### 9.3. Yaş Gruplarına Göre Performans

SVM modelinin yaş tahminindeki ortalama mutlak hatası (MAE) yaş gruplarına göre aşağıdaki gibidir.

| Yaş Grubu | Örnek Sayısı | MAE (yıl) |
|---|---:|---:|
| 0–12 | 321 | 6.72 |
| 13–19 | 136 | 7.85 |
| 20–35 | 1270 | 5.07 |
| 36–50 | 473 | 6.82 |
| 51–65 | 283 | 10.59 |
| 66+ | 136 | 19.85 |

En düşük yaş tahmin hatası 20–35 yaş grubunda elde edilmiştir. 66 yaş ve üzerindeki grupta hata belirgin şekilde artmıştır.

### 9.4. Hizalanmamış Görüntülerde Performans

Hizalanmamış test görüntüleri ayrıca değerlendirilmiştir. Bu alt kümede 639 görüntü bulunmaktadır.

| Model | Accuracy | F1 | Yaş MAE (yıl) |
|---|---:|---:|---:|
| SVM | 72.77% | 0.6641 | 16.86 |
| Random Forest | 69.64% | 0.6326 | 18.61 |

Hizalanmamış görüntülerde performans düşmüştür. Bu sonuç, yüz hizalamanın klasik makine öğrenmesi yöntemleri açısından önemli olduğunu göstermektedir.

Not: Hizalanmış ve hizalanmamış sonuçlar farklı örnek sayılarından elde edilmiştir. Bu nedenle doğrudan eşit koşullarda yapılmış bir karşılaştırma olarak yorumlanmamalıdır.

### 9.5. Robustness (Dayanıklılık) Deneyleri

Modellerin farklı görüntü koşullarındaki performansını değerlendirmek amacıyla robustness testleri gerçekleştirilmiştir.

İncelenen koşullar:

- Orijinal görüntü
- Karanlık görüntü
- Aşırı parlak görüntü
- Düşük kontrast
- Bulanık görüntü
- Gürültülü görüntü
- Düşük JPEG kalitesi
- Yan gölge

Bu deneylerin sonuçları `outputs/results/classical_robust_metrics.csv` dosyasında saklanmıştır. Koşullara göre tahmin sonuçları `outputs/predictions/` klasöründe bulunmaktadır.

### 9.6. Template Matching Deneyleri

`data/assets/` klasöründeki şablonlar kullanılarak template matching yöntemi uygulanmıştır.

Göz bölgeleri üzerinde eşleştirme yapılmış ve sonuçlar test görüntüleri ile robustness koşulları için değerlendirilmiştir.

Deney sonuçları:

- `outputs/results/classical_template.csv`
- `outputs/results/classical_template_detay.csv`

dosyalarında saklanmıştır.

### 9.7. Üretilen Dosyalar

Klasik makine öğrenmesi deneyleri sonucunda aşağıdaki çıktılar oluşturulmuştur:

- `models/classical/`: Eğitilmiş modeller ve model seçimi bilgisi.
- `outputs/results/`: Test, robustness ve template matching metrikleri.
- `outputs/predictions/`: Görüntü bazında tahmin sonuçları.
- `outputs/figures/`: Confusion matrix görselleri.
- `outputs/benchmarks/`: Eğitim ve çıkarım süreleri ile bellek ölçümleri.

### 9.8. Sonuç

Deneyler sonucunda SVM, cinsiyet sınıflandırması ve yaş tahmini görevlerinde Random Forest modelinden daha başarılı olmuştur. Yüz hizalamanın performans üzerinde önemli etkisi olduğu görülmüştür. Ayrıca yaş tahminindeki hata, yaş gruplarına göre değişiklik göstermiş ve ileri yaş grubunda artmıştır.

Bu çalışmada ırk bilgisi model özelliği, hedef değişken veya model seçim ölçütü olarak kullanılmamıştır.

## 10. Birleştirilmiş depo ve Streamlit arayüzü

Bu depo, `ardaatila/ostimproje` veri hattı ve deney çıktıları ile `sevvlerdgn/ostimproje` klasik model kodu ve modellerini bir araya getirir. Kaynak depolardaki katkı ve atıflar korunmuştur. Streamlit arayüzü ve model adaptörleri bu birleştirilmiş sürüme eklenmiştir.

Sanal ortam etkinleştirildikten sonra arayüzü başlat:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-app.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Arayüz varsayılan olarak yalnızca bu bilgisayardan erişilebilir. Başka cihazlara açmak için sunucu adresini değiştirmeden önce ağ erişimini ayrıca güvenli biçimde yapılandırın.

`models/classical/` içindeki hazır klasik modeller HOG/LBP ile yaş ve cinsiyet tahmini sağlar. İsteğe bağlı DeepFace ve MediaPipe bağımlılıklarının kurulumu `requirements-app.txt` ve `src/landmarks.py` içinde açıklanmıştır. DeepFace ağırlıkları ilk çalıştırmada kullanıcı önbelleğine indirilir.
