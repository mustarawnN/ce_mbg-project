"""Projenin ortak ayarları.

Sabit sayılar kodun içine gömülmez, buradan okunur.

Bölümler ve sahipleri (her hat yalnızca kendi bölümüne yazar; Ali gözden geçirir):
  1. Yollar                       : DATA_DIR, RAW_DIR, PROCESSED_DIR, RUNS_DIR, DB_PATH ...   [Ali]
  2. Kalp (HEART_*, HEATMAP_*, RHYTHM_*) : frekans bandı, filtre, kayıt koşulları, ısı haritası [Mustafa]
  3. Ön işleme (PREPROC_*)        : okuma ölçeği, bellek, FFmpeg, FPS/süre sınırları           [Ali]
  4. Kalite (QUALITY_*)           : bulanıklık, pozlama, kadraj dışı eşikleri                  [Ali]
  5. Sabitleme (STAB_*)           : global hizalama yöntemi ve eşikleri                        [Ali]
  6. CLAHE (CLAHE_*)              : kontrast iyileştirme (yalnızca kalp, isteğe bağlı)          [Ali]
  7. Yüzme (SWIM_*)               : plaka ölçüleri, kenar maskesi, hız/donma eşikleri...        [Vahit]
  8. İstatistik (STATS_*)         : test seçimi, EC50 ayarları...                              [Vahit]
  9. Arayüz / rapor (UI_*, REPORT_*)                                                            [Ali]

Kalp bölümü ön işlemeden önce gelir: ön işlemenin kalp için FPS/süre sınırları oradaki
HEART_* değerlerinden türetilir (aynı sayı iki yerde tutulmaz).

Analiz türüne göre değişen ayarlar sözlük olarak tutulur; anahtarlar AnalysisType değerleridir
("kalp", "yuzme"). Okumak için: setting_for(PREPROC_SCALE, meta.analysis_type).

Dağıtım (ör. Hugging Face Spaces) için veri klasörü DAPHNIA_DATA_DIR ortam değişkeniyle değiştirilebilir.

Sorumlu: Ali (yapı ve gözden geçirme)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 1. Yollar [Ali]
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = Path(os.environ.get("DAPHNIA_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR: Path = DATA_DIR / "raw"                       # yüklenen orijinal videolar
PROCESSED_DIR: Path = DATA_DIR / "processed"
NORMALIZED_DIR: Path = PROCESSED_DIR / "normalized"    # FFmpeg ile sabit FPS'e çevrilmiş videolar (önbellek)
RUNS_DIR: Path = PROCESSED_DIR / "runs"                # run başına artefaktlar (artifacts.npz, preprocess.json)
WORK_DIR: Path = PROCESSED_DIR / "work"                # run_id'siz çağrılar için geçici np.memmap kare dosyaları
GROUND_TRUTH_DIR: Path = DATA_DIR / "ground_truth"     # elle sayım / elle işaretleme CSV'leri
DB_PATH: Path = Path(os.environ.get("DAPHNIA_DB_PATH", DATA_DIR / "daphniavision.db"))
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv")

# ---------------------------------------------------------------------------
# 2. KALP ANALİZİ [Mustafa]
# ---------------------------------------------------------------------------

# Referans veri seti: data/raw/1-Cardiac physiology comparison/
#   19 kontrol videosu, 20x objektif, 1280x1024, gri tonlu, H.264, 30 FPS (sabit), 2000 kare (~66,7 sn).
#   İlk ölçümlerde kalp ~1,0-1,15 Hz (30 FPS'e göre 61-68 BPM) atıyor (video 1 ve 15).

# Kalp frekans bandı (Hz). 1 Hz = 60 BPM.
# 0,33 Hz = 20 BPM, 9,0 Hz = 540 BPM.
# Alt sınır 0,33 Hz: yüksek dozda madde kalbi yavaşlatabilir (referans videolardaki en yavaş kalp
#   32 BPM). 0,5 Hz'te (30 BPM) yavaşlamış kalp hiç görülemezdi; 0,33 Hz'te 20 BPM'e kadar ölçülür.
#   Daha aşağısı vücut kaymasının (0,1-0,25 Hz) bandına girer.
#   (İlk taslakta 2,0 Hz'ti; o değer bu videolardaki kalp sinyalini tamamen silerdi.)
#   Alt sınır düştüğü için yavaş vücut kayması daha az elenir; sabitleme ve güvenilirlik skoru önem kazanır.
# Üst sınır 9 Hz: daha hızlı atan kalpler (ör. ileride gerçek hızda çekilmiş MBG videoları,
#   kafein: ~420 BPM = 7 Hz) de kapsansın diye korunuyor. 30 FPS'te Nyquist sınırı 15 Hz.
# Bandın altı (vücut kayması, ışık değişimi) ve üstü (kamera gürültüsü) filtrelenir (RSK-02).
HEART_BAND_HZ = (0.33, 9.0)

# Kalbi ARAMA bandı (ısı haritası ve yöntem seçimi). Ölçüm bandından dar tutulur: alt ucu 0,33 Hz'e
# indirince ısı haritası yavaş vücut kaymasını "atan bölge" sanıyor ve kalbi yanlış yerde buluyordu
# (referans video 1'de 61,5 yerine 39,3 BPM). Arama 0,5 Hz'te kalır; kalp bulunduktan sonra ölçüm
# geniş bantla yapılır, yani yavaşlamış kalp yine ölçülür (gerekirse bölge elle çizilir).
HEART_SEARCH_BAND_HZ = (0.5, 9.0)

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
# Art arda en çok bu kadar atımın kaçırıldığı varsayılır; daha çoğu gerçek duraksama sayılır.
RHYTHM_MAX_MISSED_BEATS = 3
# Boşlukta aranan tepe, sinyalin genel salınım genliğinin bu oranı kadar belirgin olmalı.
RHYTHM_MISSED_PEAK_FRACTION = 0.25
# Boşluğun kenarlarından bu kadar içeri girilir (komşu atımların eteği tepe sanılmasın).
RHYTHM_MISSED_MARGIN = 0.25
# Bölme sonrası aralıklar ortanca aralığın bu katından kısaysa bölme kabul edilmez.
RHYTHM_MISSED_MIN_RATIO = 0.5

# Güvenilirlik skoru (0-1) bu değerin altındaysa sitede "elle kontrol edin" uyarısı gösterilir.
HEART_QUALITY_WARN_BELOW = 0.5

# Işık titremesi: ölçülen kalp hızındaki salınımın genliği, kalp bölgesinin DIŞINDA da kalptekinin
# bu katından fazlaysa salınım bütün görüntüdedir, yani kalp değil ışıktır.
# Ölçülen oran: titremesiz referans videolarda 0,007-0,04; Kontrol 13, 19 ve 20'de 0,38-0,44.
# Titreme denetimi: ölçülen frekanstaki salınım enerjisinin en güçlü %5 noktada toplanan kısmı
# bunun altındaysa salınım kadrana yayılmıştır, yani kalp değil ışıktır. 22 gerçek videoda ölçüldü:
# titremeli videolarda %16-24, kalbin gerçekten attığı videolarda %50-90.
HEART_FLICKER_MIN_CONCENTRATION = 0.35

# Sonuç sayfasında elle çizilen kalp bölgesi en az bu kadar piksel olmalı (analiz edilen kare boyutunda).
# Daha küçük çizim (ör. yanlışlıkla tek tıklama) kalp bölgesi sayılmaz; sinyal birkaç pikselden çıkmaz.
# Analiz öncesi "kalbi elle seç" önizlemesinde ortalaması alınan kare sayısı.
HEART_PREVIEW_FRAMES = 30
# Odak (netlik) denetimi: otomatik bulunan kalp bölgesi odak dışıysa kabul edilmez.
HEART_FOCUS_WINDOW = 25     # netliğin ölçüldüğü kutu kenarı (piksel)
# Bölge, karenin en az bu kadarından daha net olmalı. 19 referans + 1 deney videosunda ölçüldü:
# kalbin doğru bulunduğu videolarda sıra %49-71, titremeden bozulmuş videolarda %17-40,
# kalbin yanlış (bulanık) yerde bulunduğu videoda %41 (aynı videoda gerçek kalp %79).
HEART_FOCUS_MIN_RANK = 0.45
HEART_MANUAL_ROI_MIN_PIXELS = 9

# ---------------------------------------------------------------------------
# 3. Ön işleme [Ali]
# ---------------------------------------------------------------------------

FFMPEG_BIN: str = os.environ.get("DAPHNIA_FFMPEG", "ffmpeg")
FFPROBE_BIN: str = os.environ.get("DAPHNIA_FFPROBE", "ffprobe")
FFMPEG_TIMEOUT_S: int = 1800

# Okuma ölçeği (ekip kararı: her iki türde 0,5). 1080p -> 960x540; kalp referans videoları 1280x1024 -> 640x512.
#   Kalp : 1200 kare x 960x540 ~ 620 MB;  Yüzme: 5400 kare x 960x540 ~ 2,8 GB (diskte, np.memmap)
PREPROC_SCALE: dict[str, float] = {"kalp": 0.5, "yuzme": 0.5}
# Kare atlama yok (ekip kararı): kalpte atım zamanlaması, yüzmede hız doğruluğu için tüm kareler gerekli.
PREPROC_STEP: dict[str, int] = {"kalp": 1, "yuzme": 1}
# Kareler RAM yerine diskte tutulur (np.memmap); hatlar normal NumPy dizisi gibi kullanır.
PREPROC_USE_MEMMAP: bool = True
# Hata ayıklama için: True ise run bittikten sonra geçici kare dosyaları silinmez.
PREPROC_KEEP_WORK_FILES: bool = False

# FFmpeg normalizasyonu: yalnızca kaynak VFR ise veya codec güvenli listede değilse yapılır.
PREPROC_SAFE_CODECS: tuple[str, ...] = ("h264", "hevc", "mpeg4", "mjpeg")
PREPROC_NORMALIZE_CRF: int = 16          # görsel olarak kayıpsıza yakın; kalbin hafif parlaklık değişimi korunur
PREPROC_NORMALIZE_PRESET: str = "veryfast"
PREPROC_STANDARD_FPS: tuple[float, ...] = (24.0, 25.0, 30.0, 50.0, 60.0, 120.0, 240.0)

# VFR tespiti (kare aralıklarından): değişkenlik katsayısı veya bir aralığın medyana oranı eşiği aşarsa VFR sayılır.
PREPROC_VFR_CV_THRESHOLD: float = 0.05
PREPROC_VFR_GAP_FACTOR: float = 1.5
# OpenCV ile okunan kare sayısı ffprobe paket sayısından en fazla bu kadar farklıysa ffprobe zamanları kullanılır.
PREPROC_TIMESTAMP_COUNT_TOLERANCE: int = 3

# Çekim standardı sınırları (altındaysa uyarı verilir, analiz durdurulmaz).
# Kalp değerleri Mustafa'nın HEART_* ayarlarından gelir; yüzme değerleri Vahit SWIM_* ekleyince oradan alınmalı.
MIN_FPS: dict[str, float] = {"kalp": float(HEART_MIN_FPS), "yuzme": 25.0}
RECOMMENDED_FPS: dict[str, float] = {"kalp": float(HEART_RECOMMENDED_FPS), "yuzme": 30.0}
# Telefonlar "30 FPS" derken 29,97 kaydeder. Bu kadarlık fark sınırın altı sayılmaz; yoksa
# uyarı "kare hızı düşük (30.0); en az 30 olmalı" gibi kendi kendisiyle çelişen bir cümle oluyor.
FPS_TOLERANCE = 0.01
MIN_DURATION_S: dict[str, float] = {"kalp": float(HEART_MIN_RECORD_SECONDS), "yuzme": 150.0}
EXPECTED_DURATION_S: dict[str, float] = {"kalp": float(HEART_RECORD_SECONDS), "yuzme": 180.0}

# ---------------------------------------------------------------------------
# 4. Kalite kontrolü [Ali]
# ---------------------------------------------------------------------------

QUALITY_ANALYSIS_SCALE: float = 0.5      # kalite ölçümleri karelerin bu oranda küçültülmüş kopyasında yapılır (hız)
QUALITY_BLUR_REL_THRESHOLD: float = 0.5  # Laplace varyansı video medyanının %50'sinin altındaysa kare bulanık
QUALITY_DARK_MEAN: float = 20.0          # ortalama parlaklık (0-255) bunun altındaysa çok karanlık
QUALITY_BRIGHT_MEAN: float = 235.0       # ortalama parlaklık bunun üstündeyse çok parlak
QUALITY_SATURATED_LEVEL: int = 250
QUALITY_SATURATED_FRACTION: float = 0.25  # piksellerin %25'inden fazlası doymuşsa çok parlak
QUALITY_MAX_SHIFT_FRACTION: float = 0.15  # sabitleme kayması kare boyutunun %15'ini aşarsa kadraj dışı sayılır
QUALITY_BAD_FRAME_WARN_RATIO: float = 0.10  # sorunlu kare oranı %10'u aşarsa video geneli uyarı

# ---------------------------------------------------------------------------
# 5. Sabitleme (yalnızca GLOBAL hizalama) [Ali]
# ---------------------------------------------------------------------------

STAB_ENABLED: dict[str, bool] = {"kalp": True, "yuzme": True}
# "phase" : phaseCorrelate, yalnızca öteleme (hızlı, varsayılan)
# "ecc"   : findTransformECC MOTION_EUCLIDEAN, öteleme + dönme
# "auto"  : örnek karelerde dönme ölçülür; eşiği aşarsa ecc, değilse phase
STAB_METHOD: dict[str, str] = {"kalp": "auto", "yuzme": "phase"}
STAB_ESTIMATE_SCALE: float = 0.5         # hareket, karelerin bu oranda küçültülmüş kopyasında ölçülür
STAB_ESTIMATE_WITH_CLAHE: bool = True    # hareket CLAHE'li geçici kopyada ölçülür, düzeltme CLAHE'siz karelere uygulanır
STAB_REFERENCE_FRAMES: int = 15          # referans = ilk iyi karelerin medyanı
STAB_MIN_PHASE_RESPONSE: float = 0.03    # phaseCorrelate güveni bunun altındaysa kare 'hizalanamadı' sayılır
STAB_ECC_ITERATIONS: int = 50
STAB_ECC_EPS: float = 1e-4
STAB_AUTO_SAMPLE_EVERY: int = 30         # "auto" modunda dönme kontrolü için her N karede bir örnek
STAB_AUTO_ROTATION_DEG: float = 0.5      # örneklerde |açı| bunu aşarsa ECC kullanılır

# ---------------------------------------------------------------------------
# 6. CLAHE [Ali]
# ---------------------------------------------------------------------------
# Kural: BPM sinyali her zaman CLAHE'SİZ kareden (PreprocessedVideo.frames) çıkarılır.
# CLAHE'li kopya (frames_enhanced) yalnızca ısı haritası ve ekranda gösterim içindir. Yüzmede kullanılmaz.

CLAHE_ENABLED: dict[str, bool] = {"kalp": True, "yuzme": False}
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)

# ---------------------------------------------------------------------------
# 7. Yüzme [Vahit] — değerleri Vahit ekler
# ---------------------------------------------------------------------------
# SWIM_PLATE_ROWS, SWIM_PLATE_COLS = 4, 6
# SWIM_PLATE_SIZE_MM = (127.7, 85.5)
# SWIM_EDGE_MASK_RATIO = 0.10
# SWIM_EXPECTED_BLOB_AREA_PX = 180      # 1080p'de; 0,5 ölçekte ~45 piksel (PreprocessedVideo.scale ile çevrilmeli)

# ---------------------------------------------------------------------------
# 8. İstatistik [Vahit] — değerleri Vahit ekler
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 9. Arayüz / rapor [Ali]
# ---------------------------------------------------------------------------

# 'Elle kontrol edin' uyarısının eşiği kalp hattının ayarıdır; aynı değer burada ayrıca tutulmaz.
LOW_RELIABILITY_THRESHOLD: float = HEART_QUALITY_WARN_BELOW
REPORT_DISCLAIMER: str = "Yalnızca Araştırma ve Eğitim Amaçlıdır — Klinik Tanı İçin Kullanılamaz"


def setting_for(setting: dict[str, Any], analysis_type: Any) -> Any:
    """Analiz türüne göre değişen bir ayarı okur. analysis_type AnalysisType veya 'kalp'/'yuzme' olabilir."""
    key = getattr(analysis_type, "value", analysis_type)
    return setting[key]


def preprocessing_settings(analysis_type: Any) -> dict[str, Any]:
    """Bir analiz türü için kullanılan ön işleme ayarlarının özeti (tekrarlanabilirlik için run klasörüne yazılır)."""
    return {
        "scale": setting_for(PREPROC_SCALE, analysis_type),
        "step": setting_for(PREPROC_STEP, analysis_type),
        "use_memmap": PREPROC_USE_MEMMAP,
        "stabilize": setting_for(STAB_ENABLED, analysis_type),
        "stab_method": setting_for(STAB_METHOD, analysis_type),
        "stab_estimate_scale": STAB_ESTIMATE_SCALE,
        "stab_estimate_with_clahe": STAB_ESTIMATE_WITH_CLAHE,
        "clahe": setting_for(CLAHE_ENABLED, analysis_type),
        "clahe_clip_limit": CLAHE_CLIP_LIMIT,
        "clahe_tile_grid": list(CLAHE_TILE_GRID),
        "normalize_crf": PREPROC_NORMALIZE_CRF,
    }
