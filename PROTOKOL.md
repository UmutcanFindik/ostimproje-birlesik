# PROTOKOL.md

# UTKFace Yaş ve Cinsiyet Analizi — Deney ve Raporlama Protokolü

> **Durum:** Kaynak kodla karşılaştırılarak genişletilmiş protokol. Kodda bulunmayan özellikler (ör. otomatik veri artırma veya subject-level split) uygulanıyormuş gibi kabul edilmez. Her deney, kullanılan commit ve veri paketiyle kaydedilmelidir.

## 1. Amaç ve kapsam

Bu protokol; UTKFace veri hazırlama, yüz tespiti/hizalama, veri bölme, HOG/LBP özellik çıkarımı, klasik model eğitimi, nihai test, dayanıklılık deneyleri ve Streamlit demosunun tutarlı yürütülmesini tanımlar.

Görevler:
- Cinsiyet: ikili sınıflandırma.
- Yaş: sürekli değer tahmini (regresyon).
- Yaş grubu: sürekli yaş tahmininden türetilen ikincil raporlama ölçütü.
- `race`: model hedefi değildir; yalnızca veri denetimi/etiketli alt grup raporlaması için kullanılabilir ve kullanım gerekçesi açıkça belirtilmelidir.

Çıktılar kimlik tespiti, işe alım, sağlık, güvenlik veya başka gerçek hayat kararları için kullanılmaz. Cinsiyet etiketi veri kümesinin ikili etiket şemasını yansıtır; kişinin toplumsal cinsiyet kimliğini belirlemez.

## 2. Tek veri kaynağı ve veri paketi

1. Tüm deneyler aynı onaylanmış UTKFace veri paketi ve aynı `master192` görüntü seti üzerinden yürütülür.
2. Beklenen ana görüntü boyutu `192×192` PNG'dir (`src/config.py: MASTER_SIZE=192`).
3. Veri arşivleri ve önbellekler depoda bulunmayabilir; paket sürümü, edinim tarihi ve SHA-256 özeti deney kaydına yazılmalıdır.
4. Arşiv açıldıktan sonra beklenen dizinler ve split CSV dosyaları kontrol edilmeden eğitim başlatılmaz.
5. Kayıp, bozuk, yinelenen ve eşleşmeyen kayıt sayıları raporlanır.
6. Veri kümesinin lisans/kullanım koşulları ve yüz görüntülerini işleme izni ayrıca gözetilir.

## 3. Yüz tespiti ve ön işleme

1. Ana dedektör Haar Cascade'dir. Güncel parametreler `src/config.py` içindeki `DET` sözlüğünden okunur.
2. Pilot parametre kararı `PILOT_KARAR.md` içinde tutulur; kaynak kod ile belge farklıysa koşu durdurulur ve uyuşmazlık giderilir.
3. Her görüntü için durum alanı saklanır: okunamayan, yüz bulunamayan, hizalanan, hizalanamayan ve çoklu yüz nedeniyle elenen kayıtlar birbirinden ayrılır.
4. Çoklu yüz seçiminde kullanılan skor ve belirsizlik eşiği `src/preprocess.py` ile aynı olmalıdır.
5. `ok_aligned` ve `ok_unaligned` örnekler birleştirilerek tek bir homojen giriş kümesi gibi raporlanmaz.
6. Düşük çözünürlük, hizalama yöntemi ve çoklu yüz işaretleri metadata'da korunur; ilgili metrikler bu kırılımlarda da verilir.
7. Eğitim ve uygulama ön işlemesi aynı olmalıdır. Eşdeğerlik sağlanana kadar Streamlit'te kare kırpma ile üretilen hizasız girişlerin klasik model çıktıları, hizalanmış test performansıyla aynı koşulda kabul edilmez.

## 4. Veri bölme ve sızıntı kontrolü

1. Sabit rastgelelik tohumu: `SEED=42`.
2. Hedef oranlar: %70 train, %15 validation, %15 test (`VAL_RATIO=0.15`, `TEST_RATIO=0.15`).
3. Mevcut `src/split_data.py`, `gender + age_group` birleşik tabakası üzerinden stratified bölme yapar.
4. Train, validation ve test `img_id` kümelerinin kesişimi sıfır olmalıdır; kodda bu kontrol assert ile yapılır.
5. Bu kontrol görüntü düzeyinde ayrışmayı doğrular. Kaynak dosyalarda güvenilir kişi/subject kimliği bulunup kişi düzeyinde ayrım ayrıca uygulanmadıkça **subject-exclusive split** iddiası kullanılmaz.
6. Her split'in örnek sayısı, cinsiyet ve yaş grubu dağılımı raporlanır. `part`, `align_method`, `low_res`, `multi_face_resolved` ve `race` dağılımları denge/eleme denetimi olarak incelenebilir; bunların stratification hedefi olduğu varsayılmaz.
7. Bölme dosyaları üretildikten sonra elle değiştirilmez. Değişiklik gerekiyorsa tüm split'ler aynı seed ve sürümle yeniden oluşturulur.

## 5. Eğitim ve model seçimi

1. Hiperparametre/model seçimi yalnızca train ve validation verileriyle yapılır.
2. Test kümesi model, özellik kümesi, CLAHE seçimi veya hiperparametre seçmek için kullanılmaz.
3. `python -m src.classical.train --quick` yalnızca hızlı çalışma/duman testi içindir. Bu modun modeli veya metrikleri nihai akademik sonuç olarak raporlanamaz.
4. Nihai eğitim komutu:
   ```bash
   python -m src.classical.train
   ```
5. Tam eğitim sonrasında `models/classical/selected.json` dosyasındaki `quick` alanının `false` olduğu kontrol edilir. Bu alan elle değiştirilerek tam eğitim yapılmış gibi gösterilemez.
6. Eğitim çıktıları; model ailesi, görev, özellik kümesi, CLAHE seçimi, hiperparametre, train/validation örnek sayısı, seçim metriği ve çalışma süresini içermelidir.
7. Cinsiyet modeli için mevcut eğitim kodundaki seçim metriği macro-F1; yaş regresyonu için MAE'dir. Rapor bu ayrımı korur.
8. Random Forest ve SVM karşılaştırmaları aynı split, aynı özellik üretim kuralları ve aynı validation verisiyle yapılır.
9. Eğitimde `StandardScaler` ve varsa PCA, scikit-learn Pipeline içinde yalnızca train verisine fit edilir; validation/test verisine yeniden fit edilmez.

## 6. Görüntü dönüşümleri ve özellik çıkarımı

1. Klasik model hattı, `src/classical/common.py` ile uyumlu olmalıdır.
2. Ana görüntü `192×192` kaynaktan `128×128` RGB özellik girdisine yeniden boyutlandırılır.
3. CLAHE seçeneği LAB renk uzayının L kanalına uygulanır (`clipLimit=2.0`, `tileGridSize=(8,8)`); ardından gri ton dönüşümü yapılır.
4. HOG ve LBP özellikleri aynı tanımlı fonksiyonlarla üretilir. Özellik grupları `hog`, `lbp`, `hoglbp` olarak ayrı deneylenebilir.
5. CLAHE açık/kapalı koşulları ayrı deney koşullarıdır; sonuçlar birbiriyle karıştırılmaz.
6. Kaynak koddaki bu klasik hat için `train.py` içinde ayrıca görüntü veri artırma adımı görünmemektedir. Veri artırma yapılmış gibi raporlanmamalıdır. İleride eklenirse yalnızca train üzerinde ve ayrı sürüm/deney olarak uygulanır.
7. Normalizasyon/PCA istatistikleri yalnızca train'den öğrenilir. Validation/test yalnızca `transform` edilir.

## 7. Nihai test

1. Tam eğitim ve model seçimi tamamlandıktan sonra bir kez nihai test yapılır:
   ```bash
   python -m src.classical.evaluate
   ```
2. Test sonuçlarına bakılarak model/hiperparametre değiştirilmez. Değişiklik gerekirse yeni deney sürümü ve yeni ayrılmış test stratejisi tanımlanmalıdır.
3. Ana metrikler:
   - Cinsiyet: accuracy, precision, recall, F1, macro-F1 ve confusion matrix.
   - Yaş: MAE (yıl), ±5 yıl içinde tahmin oranı ve yaş grubu doğruluğu.
4. Her metrik örnek sayısıyla (`n`) birlikte raporlanır.
5. Genel test sonucu yanında `age_group`, `status`, `align_method`, `brightness_group` ve `contrast_group` kırılımları, ilgili metadata mevcutsa raporlanır.
6. Hizalanmış test örnekleri ana klasik model test koşuludur. Hizasız örnekler ayrı deney olarak raporlanır; ana hizalı test metriğine sessizce eklenmez.
7. Cinsiyet sınıfları için sınıf dağılımı ve macro-F1 verilmelidir; yalnızca accuracy ile yetinilmez.
8. Yaş gruplarında örnek sayıları gösterilir. Küçük gruplar için kesin/kararlı performans iddiası kurulmaz.

## 8. Ortak benchmark alt kümesi

1. `data/splits/benchmark_subset.csv`, test kümesinden seçilmiş sabit 1.000 `img_id` içermesi hedeflenen ortak karşılaştırma listesidir.
2. Dosyanın gerçekten 1.000 benzersiz ID içerdiği, hepsinin test kümesinde bulunduğu ve split dışına taşmadığı kontrol edilmelidir.
3. Mevcut `src/classical/evaluate.py`, benchmark sonuçlarını test tahminleri içinden bu ID'lerle filtreler. Ana tahmin dosyası hizalanmış örneklerden üretildiği için fiilen değerlendirilen örnek sayısı 1.000'den az olabilir. Bu nedenle raporda `benchmark_subset` için gerçek `n` zorunlu olarak yazılır.
4. Eğer amaç tam 1.000 hizalı test örneğini karşılaştırmaksa alt küme hazırlanırken `test ∩ ok_aligned` kümesinden 1.000 ID seçilmeli ve bu kural belgelenmelidir.
5. Aynı benchmark ID listesi tüm modeller ve karşılaştırmalı koşullar için kullanılır; dosya hash'i koşu kaydına eklenir.
6. Hız/bellek karşılaştırmasında donanım, süreç sayısı, önbellek durumu ve tekrar sayısı sabitlenir. Tek bir ölçüm yerine mümkünse tekrarlı koşuların medyanı ve dağılımı verilir.

## 9. Dayanıklılık (robustness) deneyleri

1. Kodda tanımlı koşullar: orijinal, karanlık, aşırı parlak, düşük kontrast, bulanık, gürültülü, düşük JPEG kalitesi ve yan gölge.
2. Her bozulma koşulunda kullanılan dönüşüm parametreleri ve uygulama sırası kaydedilir.
3. Etiketli ve sabit test görüntüleri üzerinde gerçek hedeflerle ölçüm yapılmadıkça yalnızca tahmin değişimi/tutarlılığı raporlanır.
4. Tahmin tutarlılığı, doğruluk veya genelleme başarımı olarak adlandırılmaz.
5. Bozulmuş görüntüler model seçimi için test kümesinden validation'a taşınmadıkça kullanılmaz; test verisi nihai değerlendirme için korunur.
6. Her koşulda hata veren/işlenemeyen örnek sayısı ayrıca raporlanır.

## 10. Streamlit ve alternatif backend'ler

1. Streamlit demo komutu:
   ```bash
   python -m streamlit run app.py --server.address 127.0.0.1
   ```
2. Klasik model ve DeepFace ayrı backend'lerdir; sonuçları tek modelin çıktısı gibi birleştirilmez.
3. DeepFace ve MediaPipe opsiyonel bağımlılıklardır. Kullanılan sürümler ve model ağırlıkları kaydedilir.
4. Klasik model tahmini için eğitimle aynı yüz tespit/hizalama hattı kullanılmalıdır.
5. Hizalama başarısızsa klasik model için güvenli varsayılan davranış tahmin vermemek ve kullanıcıdan uygun görüntü istemektir. Hizasız tahmin sunulacaksa ayrı deney/uyarı ve ayrı performans raporu gerekir.
6. Arayüzde kullanılan hizalama yöntemi kullanıcıya gösterilir. Hata durumları açıkça bildirilir.
7. Demo tahminleri, test kümesi metriklerinin yerine geçmez.

## 11. Kayıt, tekrarlanabilirlik ve dosya adlandırma

Her deney için aşağıdakiler saklanır:

- Git commit SHA ve dal;
- çalıştırma tarihi/saati;
- işletim sistemi, Python, OpenCV, NumPy, scikit-learn ve ilgili paket sürümleri;
- CPU/GPU, RAM ve işlemci sayısı;
- veri paketi kimliği ve dosya hash'leri;
- split CSV ve benchmark ID dosyalarının hash'leri;
- çalıştırılan komut ve `--quick` kullanımı;
- özellik kümesi, CLAHE ve hiperparametreler;
- seçilen model aileleri ve `selected.json`;
- test tahmin CSV'leri, metrik CSV'leri, confusion matrix ve benchmark çıktıları;
- hata/istisna logları.

Çalışma kaydı ile model dosyaları birbirine bağlanmalı; eski model dosyaları yeni sonuçlarla karıştırılmamalıdır.

## 12. Kabul kapıları ve teslim öncesi kontrol listesi

- [ ] Veri paketi ve split dosyaları doğru konumda.
- [ ] Split ID kesişimleri sıfır.
- [ ] Benchmark ID'leri benzersiz ve test split'ine ait; gerçek `n` raporlanmış.
- [ ] `DET` yapılandırması `PILOT_KARAR.md` ile aynı.
- [ ] Eğitim/uygulama ön işleme eşdeğerliği test edilmiş veya fark açıkça sınırlandırılmış.
- [ ] Tam eğitim `--quick` olmadan tamamlanmış.
- [ ] `selected.json` `quick: false` gösteriyor.
- [ ] Nihai değerlendirme test kümesiyle bir kez yapılmış.
- [ ] Hizasız örnekler ayrı raporlanmış.
- [ ] Robustness tutarlılığı doğruluk olarak sunulmamış.
- [ ] README metrikleri gerçek güncel çıktı CSV'leriyle eşleştirilmiş.
- [ ] Otomatik testler çalıştırılmış ve sonuçları kaydedilmiş.
- [ ] Kişisel veri, veri lisansı ve demo uyarıları korunmuş.

## 13. Protokol değişiklik yönetimi

Protokol değişikliği; tarih, gerekçe, etkilenen kod/dosya, önceki ve yeni davranış ve yeniden çalıştırılması gereken deneylerle birlikte commit edilmelidir. Test kümesi sonuçları görüldükten sonra yapılan protokol değişiklikleri aynı deneyin geriye dönük kuralı gibi uygulanamaz; yeni deney sürümü olarak raporlanır.
