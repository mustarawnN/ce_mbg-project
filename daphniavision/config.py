# Projenin ortak ayarları.
# Klasör yolları (data/raw, data/processed vb.), veritabanı yolu, minimum FPS ve kayıt süresi,
# kalp frekans bandı (Hz), filtre derecesi, CLAHE ayarları ve ritim eşikleri burada tanımlanır.
# Yüzme analizi ayarları: plaka düzeni (4x6) ve ölçüleri (127,7 x 85,5 mm), kuyucuk çapı,
# kenar maskesi oranı (%10), beklenen canlı boyutu (piksel), azami yüzme hızı, donma hız eşiği
# ve asgari donma süresi.
# Sabit sayılar kodun içine gömülmez, buradan okunur.


# ---------------------------------------------------------------------------
# KALP ANALİZİ
# ---------------------------------------------------------------------------

# Referans veri seti: data/raw/1-Cardiac physiology comparison/
#   19 kontrol videosu, 20x objektif, 1280x1024, gri tonlu, H.264, 30 FPS (sabit), 2000 kare (~66,7 sn).
#   İlk ölçümlerde kalp ~1,0-1,15 Hz (30 FPS'e göre 61-68 BPM) atıyor (video 1 ve 15).

# Kalp frekans bandı (Hz). 1 Hz = 60 BPM.
# 0,5 Hz = 30 BPM, 9,0 Hz = 540 BPM.
# Alt sınır referans videolara göre 0,5 Hz: ~1 Hz'lik kalp sinyali bandın içinde kalmalı.
#   (İlk taslakta 2,0 Hz'ti; o değer bu videolardaki kalp sinyalini tamamen silerdi.)
#   Alt sınır düştüğü için yavaş vücut kayması daha az elenir; sabitleme ve güvenilirlik skoru önem kazanır.
# Üst sınır 9 Hz: daha hızlı atan kalpler (ör. ileride gerçek hızda çekilmiş MBG videoları,
#   kafein: ~420 BPM = 7 Hz) de kapsansın diye korunuyor. 30 FPS'te Nyquist sınırı 15 Hz.
# Bandın altı (vücut kayması, ışık değişimi) ve üstü (kamera gürültüsü) filtrelenir (RSK-02).
HEART_BAND_HZ = (0.5, 9.0)

# Butterworth band geçiren filtrenin derecesi.
# Derece arttıkça bandın kenarları keskinleşir ama sinyal kenarlarında salınım artar.
# filtfilt sinyali iki kez (ileri + geri) süzdüğü için etkin derece bunun iki katıdır.
HEART_FILTER_ORDER = 4

# Kayıt koşulları.
# Nyquist kuralı: bir frekansı yakalamak için en az iki katı hızda örnekleme gerekir.
# Bandın üst sınırı 9 Hz olduğu için asgari 18 FPS gerekir; 30 FPS güvenli alt sınırdır.
# Referans videolar 30 FPS.
HEART_MIN_FPS = 30
HEART_RECOMMENDED_FPS = 60

# Kayıt süresi (saniye). FFT çözünürlüğü = 1 / süre:
# 66,7 sn (referans videolar) -> 0,015 Hz = 0,9 BPM; 20 sn -> 0,05 Hz = 3 BPM; 10 sn -> 0,1 Hz = 6 BPM.
# Bandın alt sınırı 0,5 Hz olduğu için kayıtta en az birkaç tam atım olmalı; 10 sn asgari süre olarak kalıyor.
HEART_RECORD_SECONDS = 20          # MBG çekim protokolü
HEART_MIN_RECORD_SECONDS = 10

# Isı haritası hesaplanmadan önce görüntünün kaç kat küçültüleceği.
# Referans videolar: 1280x1024, 2000 kare, float32: küçültmeden ~10,5 GB;
# 8 kat küçültünce (160x128) ~164 MB. Kalp küçültülmüş görüntüde hâlâ ~50x37 piksel.
HEATMAP_DOWNSCALE = 8

# Ritim: bir atım aralığı, ORTANCA (median) aralığın bu katından uzunsa duraksama / atlanan atım sayılır.
# Ortalama değil ortanca: duraksamalar ortalamayı büyütüp kendi tespitlerini zorlaştırırdı.
RHYTHM_PAUSE_FACTOR = 1.5

# Güvenilirlik skoru (0-1) bu değerin altındaysa sitede "elle kontrol edin" uyarısı gösterilir.
HEART_QUALITY_WARN_BELOW = 0.5
