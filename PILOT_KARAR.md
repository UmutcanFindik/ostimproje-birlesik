# PILOT_KARAR.md

# UTKFace Yüz Tespiti ve Hizalama Pilotu — Güncel Karar Kaydı

> **Belge durumu:** Kodla karşılaştırılarak güncellendi; ilk 500 görüntülük pilot kayıtları aktarılmıştır. 1.000 görüntülük doğrulama pilotu bu incelemede doğrulanamamıştır.
>
> **İnceleme tarihi:** 29.12.2026 · **Dal:** `main` · **İlgili yapılandırma:** `src/config.py`
> **Karar kapsamı:** Yalnızca yüz tespiti, çoklu yüz kararı ve hizalama/ön işleme hattı. Bu belge yaş veya cinsiyet modelinin nihai başarısını onaylamaz.

## 1. Amaç ve sınırlar

Bu pilotun amacı UTKFace görüntülerinde Haar Cascade tabanlı yüz bulma ve göz hizalama adımlarının parametrelerini seçmektir. Değerlendirilen başlıca ölçütler:

- yüz bulunan ve bulunamayan görüntü oranı;
- çoklu yüz nedeniyle elenen veya baskın yüz seçilerek işlenen görüntü oranı;
- hizalama ve toplam kabul oranı;
- görüntü başına medyan ve p95 işlem süresi;
- örnek görüntüler üzerinde manuel hata incelemesi.

Pilot ölçütleri, yaş MAE'si, cinsiyet doğruluğu veya model genellemesi değildir. Küçük pilot örnekleminden tüm UTKFace veri kümesine ilişkin kesin performans iddiası çıkarılamaz.

## 2. Güncel kodla doğrulanan yapılandırma

`src/config.py` dosyasındaki mevcut `DET` yapılandırması aşağıdaki gibidir:

```python
DET = dict(
    max_side=1000,
    scale=1.1,
    min_neighbors=6,
    min_frac=0.05,
    min_px=40,
    lowres_px=64,
    amb_ratio=0.7,
    chain=2,
)
```

| Parametre | Güncel değer | Kod karşılığı / yorum |
|---|---:|---|
| `max_side` | 1000 | Ön işlemde en uzun kenar için üst sınır |
| `scale` | 1.1 | `detectMultiScale` ölçek katsayısı |
| `min_neighbors` | 6 | Haar yüz adaylarının kabul eşiği |
| `min_frac` | 0.05 | Kısa görüntü kenarına göre minimum yüz boyutu oranı |
| `min_px` | 40 | Minimum yüz boyutu alt sınırı |
| `lowres_px` | 64 | Düşük çözünürlük işaretleme eşiği |
| `amb_ratio` | 0.7 | İkinci yüz skorunun birinciye göre belirsizlik eşiği |
| `chain` | 2 | İki yüz cascade'inin sırayla denenmesi |

Kod incelemesi `src/preprocess.py` içinde iki yüz cascade'inin sırayla çalıştırıldığını, ilk cascade yüz bulursa ikinci cascade'e geçilmediğini doğrulamaktadır. Çoklu yüz seçimi alan ve görüntü merkezine uzaklığı birleştiren skorla yapılır; ikinci skor birinci skorun `amb_ratio` oranını aşarsa kayıt `skipped_multi_face` olur. Bu nedenle `chain=2`, iki cascade sonucunun birleştirildiği anlamına gelmez.

`lowres_px` yapılandırmada bulunmakla birlikte ilgili işaretleme mantığının tam davranışı ve eşik kullanımı, ön işleme kodunun güncel sürümüyle birlikte değerlendirilmelidir; parametre açıklaması tek başına uygulama kanıtı değildir.

## 3. İlk 500 görüntülük pilot ızgara sonuçları

Aşağıdaki değerler mevcut karar kaydında raporlanan pilot tablosundan aktarılmıştır. Bu incelemede `pilot_grid.csv` dosyasının kendisi ve ham çalışma kaydı bağımsız olarak doğrulanamamıştır; bu nedenle değerler **önceki pilot raporunda kayıtlı sonuçlar** olarak değerlendirilmelidir.

| chain | min_neighbors | min_frac | face_found | no_face | multi_skip | multi_resolved | aligned | ok_total | ms_median | ms_p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5 | 0.05 | 0.950 | 0.050 | 0.020 | 0.134 | 0.754 | 0.930 | 48.19 | 129.34 |
| 2 | 6 | 0.05 | 0.938 | 0.062 | 0.010 | 0.112 | 0.758 | 0.928 | 48.08 | 141.40 |
| 2 | 3 | 0.08 | 0.964 | 0.036 | 0.038 | 0.184 | 0.740 | 0.926 | 43.77 | 95.69 |
| 2 | 6 | 0.08 | 0.934 | 0.066 | 0.010 | 0.098 | 0.758 | 0.924 | 45.89 | 111.44 |
| 1 | 5 | 0.05 | 0.936 | 0.064 | 0.020 | 0.134 | 0.750 | 0.916 | 49.95 | 132.05 |

Metrikler:

- `face_found`: En az bir yüz adayı bulunan görüntü oranı.
- `no_face`: Yüz adayı bulunamayan görüntü oranı.
- `multi_skip`: Çoklu yüz belirsizliği nedeniyle elenen görüntü oranı.
- `multi_resolved`: Birden fazla aday içinden baskın yüz seçilerek işlenen görüntü oranı.
- `aligned`: Başarılı göz hizalaması elde edilen görüntü oranı.
- `ok_total`: Ön işleme hattında kabul edilen görüntü oranı.
- `ms_median`, `ms_p95`: Görüntü başına medyan ve 95. yüzdelik işlem süresi.

### 3.1 Sonuçların yorumu

- `chain=2`, karşılaştırılan `chain=1` satırına göre `ok_total` oranını 0.916'dan 0.930'a çıkarmıştır. Ancak bu karşılaştırma yalnızca tabloda yer alan pilot koşulları için geçerlidir.
- `min_neighbors=6`, `min_neighbors=5` ile karşılaştırıldığında `multi_skip` oranını 0.020'den 0.010'a indirmiş; `ok_total` oranını 0.930'dan 0.928'e düşürmüştür.
- `min_neighbors=3`, daha yüksek yüz bulma ve daha düşük medyan süre göstermiş; buna karşılık `multi_skip` daha yüksek ve hizalama oranı daha düşük raporlanmıştır.
- `min_frac=0.08`, `min_neighbors=6` koşulunda `ok_total` oranı 0.924 olarak raporlanmıştır.

Bu sonuçlar, kabul oranı, hizalama ve çoklu yüz belirsizliğini birlikte değerlendirme gerekçesini destekler; istatistiksel anlamlılık veya veri kümesi geneli garantisi sağlamaz.

## 4. Karar

**Mevcut kodla uyumlu pilot parametre kararı:**

- `chain=2`
- `min_neighbors=6`
- `min_frac=0.05`
- `amb_ratio=0.7`

Diğer `DET` değerleri de `src/config.py` içindeki güncel yapılandırmada yukarıdaki tabloda gösterildiği biçimde tutulmuştur.

Kararın gerekçesi, yalnızca en yüksek yüz bulma oranını seçmek yerine kabul oranı, hizalama oranı ve çoklu yüz belirsizliğini dengelemektir. `min_neighbors=6` tercihi, raporlanan pilotta `multi_skip` oranını yarıya indirmiş; toplam kabul oranındaki düşüş 0.2 yüzde puanı olmuştur.

**Durum:** Parametreler kaynak kodda uygulanmış görünmektedir. Bu, 1.000 görüntülük final pilotun tamamlandığı anlamına gelmez.

## 5. Yüz kabul/eleme mantığı — kaynak kodla eşleştirme

`src/preprocess.py` içindeki akışa göre:

| Durum | İşlem |
|---|---|
| Görüntü okunamıyor | `skipped_unreadable` |
| Yüz bulunamıyor | `skipped_no_face` |
| Tek yüz bulunuyor | Yüz hizalama/kırpma akışına devam |
| Birden fazla yüz adayı var ve skorlar belirsiz | `skipped_multi_face` |
| Birden fazla aday var ancak ikinci aday belirsizlik eşiğini aşmıyor | En yüksek skorlu aday seçilir; `multi_face_resolved` işaretlenir |
| Gözler güvenilir biçimde bulunuyor | Şablona hizalama |
| Gözler bulunamıyor veya geometrik kontrolü geçemiyor | Kare kırpma ile `ok_unaligned` akışına alınma |

Çoklu yüz skoru kodda aşağıdaki biçimdedir:

```python
score = face_area * (1 - normalized_distance_from_image_center)
```

Uzaklık, görüntü köşegeni yarısına bölünerek normalize edilir. Uygulamadaki gerçek davranış için daima `src/preprocess.py` esas alınmalıdır.

Düşük çözünürlüklü kayıtların otomatik olarak elenmesi ile yalnızca `low_res` işaretlenmesi birbirinden ayrılmalıdır. Düşük çözünürlüklü örnekler ayrı kırılımda raporlanmalıdır.

## 6. Yedek dedektör kararı

Önceki pilot kaydında seçilen koşul için `no_face=0.062` raporlanmıştır. Önceki karar notunda kullanılan %10 eşiğinin altında olması nedeniyle YuNet yedek dedektörünün ana hatta eklenmemesi kararı korunmuştur.

Bu kararın sınırları:

- %6,2 değeri ilk 500 görüntülük pilot raporuna aittir; tüm veri kümesinin kaçırma oranı değildir.
- YuNet'in eklenmemesi, Haar Cascade'in her poz, ışık ve örtülme koşulunda yeterli olduğunu göstermez.
- Yeni veri, farklı kullanım amacı veya 1.000 görüntülük doğrulama pilotunda başarısızlık görülürse karar yeniden açılmalıdır.

## 7. Manuel contact-sheet incelemesi

Önceki karar kaydında aşağıdaki manuel gözlemler yer almaktadır. Görseller bu incelemede yeniden açılıp bağımsız olarak değerlendirilmediğinden bunlar tarihsel pilot notlarıdır.

| Görsel | İncelenen örnek | Önceki not |
|---|---:|---|
| `sheet_aligned.jpg` | 40 | 40 örnekte doğru yüz/bölge seçildiği kaydedilmiş |
| `sheet_multi_face.jpg` | 19 | Yaklaşık 4 gerçek çoklu/belirsiz yüz, 15 baskın tek yüz + yanlış pozitif aday not edilmiş |
| `sheet_no_face.jpg` | 40 | Kaçırma olasılığı; profil, eğik baş, bebek yüzü, örtülme, düşük kontrast ve gölge olarak not edilmiş |

40/40 gözlemi tüm veri kümesi için %100 doğruluk olarak yorumlanmamalıdır.

## 8. 1.000 görüntülük doğrulama pilotu — açık iş

İncelenen depo kök dosya listesinde `pilot.py` ve `pilot_grid.csv` görünmemektedir. Karar belgesinde 1.000 görüntülük final pilotun çalıştırılması gerektiği yazılı olsa da bu incelemede doğrulanabilir terminal çıktısı, CSV veya commit'e bağlı koşu kaydı bulunmamaktadır.

Bu nedenle 1.000 görüntülük pilot **tamamlandı olarak işaretlenmemelidir**.

Pilot çalıştırıldığında aşağıdaki kayıtlar eklenmelidir:

1. Çalıştırma tarihi, komut ve Git commit SHA.
2. Veri paketinin/sürümünün kimliği ve örnekleme yöntemi.
3. İşlenen tam görüntü sayısı ve her parça için örnek sayısı.
4. `DET` parametrelerinin eksiksiz dökümü.
5. `face_found`, `no_face`, `multi_skip`, `multi_resolved`, `aligned`, `ok_total` oranları.
6. Medyan ve p95 süre; donanım, işletim sistemi, Python ve OpenCV sürümü.
7. Hata/istisna kayıtları ve örnek bazında CSV.
8. İlk 500 pilotla karşılaştırma ve sapmaların açıklaması.
9. Contact sheet örneklerinin nasıl seçildiği ve manuel inceleme ölçütleri.

| Parça | n | face_found | no_face | multi_skip | multi_resolved | aligned | ok_total | medyan ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bölüm 1 | Çalıştırma sonrası | — | — | — | — | — | — | — | — |
| Bölüm 2 | Çalıştırma sonrası | — | — | — | — | — | — | — | — |
| Toplam | Çalıştırma sonrası | — | — | — | — | — | — | — | — |

Tablo gerçek çıktı olmadan doldurulmamalıdır. Pilot örneklemi veri kümesi sırasına göre ilk 1.000 dosya ise bu durum ayrıca yazılmalı; temsili örnekleme yapılmış gibi sunulmamalıdır.

## 9. Yeniden açma koşulları

Aşağıdaki durumlarda parametre kararı yeniden değerlendirilmelidir:

- 1.000 görüntülük doğrulama pilotunda `no_face` oranı %10 veya üzerine çıkarsa;
- hizalama/kabul oranı ilk pilotla anlamlı biçimde kötüleşirse;
- çoklu yüz yanlış kabul/yanlış eleme örnekleri artarsa;
- farklı görüntü kaynağı veya kullanım senaryosu hedeflenirse;
- eğitim ön işleme hattı değişirse.

Bir parametre değişikliği yapılırsa önceki ve yeni sonuçlar ayrı tutulmalı; yeni kararın hangi veri örneklemine ve commit'e dayandığı kaydedilmelidir.

## 10. İlgili dosyalar

- `src/config.py` — güncel `DET` parametreleri.
- `src/preprocess.py` — yüz tespiti, yüz seçimi, göz tespiti ve kayıt durumları.
- `src/align.py` — hizalama ve kare kırpma.
- `src/split_data.py` — veri bölme ve eleme analizi.
- `data/splits/processed_labels.csv` — işleme kayıtları için beklenen girdi.
- `data/splits/train.csv`, `val.csv`, `test.csv` — veri bölümleri.
- `PILOT_KARAR.md` — bu karar kaydı.
- `PROTOKOL.md` — deneylerin ortak kuralları.

---

**Sonuç:** `src/config.py` içindeki mevcut parametreler, önceki 500 görüntülük pilot kararına uygundur. 1.000 görüntülük doğrulama pilotu ve ham pilot çıktıları doğrulanmadan kararın daha geniş örneklemde teyit edildiği iddia edilmemelidir.
