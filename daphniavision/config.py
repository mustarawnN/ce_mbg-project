"""Projenin ortak ayarları.

Sabit sayılar kodun içine gömülmez, buradan okunur.

Bölümler ve sahipleri (her hat yalnızca kendi önekli bölümüne yazar; Ali gözden geçirir):
  1. Yollar                       : DATA_DIR, RAW_DIR, PROCESSED_DIR, RUNS_DIR, DB_PATH ...   [Ali]
  2. Ön işleme (PREPROC_*)        : okuma ölçeği, bellek, FFmpeg, FPS/süre sınırları           [Ali]
  3. Kalite (QUALITY_*)           : bulanıklık, pozlama, kadraj dışı eşikleri                  [Ali]
  4. Sabitleme (STAB_*)           : global hizalama yöntemi ve eşikleri                        [Ali]
  5. CLAHE (CLAHE_*)              : kontrast iyileştirme (yalnızca kalp, isteğe bağlı)          [Ali]
  6. Kalp (HEART_*)               : frekans bandı, filtre derecesi, ısı haritası ölçeği...      [Mustafa]
  7. Yüzme (SWIM_*)               : plaka ölçüleri, kenar maskesi, hız/donma eşikleri...        [Vahit]
  8. İstatistik (STATS_*)         : test seçimi, EC50 ayarları...                              [Vahit]
  9. Arayüz / rapor (UI_*, REPORT_*)                                                            [Ali]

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
# 2. Ön işleme [Ali]
# ---------------------------------------------------------------------------

FFMPEG_BIN: str = os.environ.get("DAPHNIA_FFMPEG", "ffmpeg")
FFPROBE_BIN: str = os.environ.get("DAPHNIA_FFPROBE", "ffprobe")
FFMPEG_TIMEOUT_S: int = 1800

# Okuma ölçeği (ekip kararı: her iki türde 0,5). 1080p -> 960x540.
#   Kalp : 1200 kare x 960x540 ~ 620 MB;  Yüzme: 5400 kare x 960x540 ~ 2,8 GB (diskte, np.memmap)
PREPROC_SCALE: dict[str, float] = {"kalp": 0.5, "yuzme": 0.5}
# Kare atlama yok (ekip kararı): kalpte 60 FPS atım zamanlaması, yüzmede 30 FPS hız doğruluğu için gerekli.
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
MIN_FPS: dict[str, float] = {"kalp": 30.0, "yuzme": 25.0}
RECOMMENDED_FPS: dict[str, float] = {"kalp": 60.0, "yuzme": 30.0}
MIN_DURATION_S: dict[str, float] = {"kalp": 15.0, "yuzme": 150.0}
EXPECTED_DURATION_S: dict[str, float] = {"kalp": 20.0, "yuzme": 180.0}

# ---------------------------------------------------------------------------
# 3. Kalite kontrolü [Ali]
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
# 4. Sabitleme (yalnızca GLOBAL hizalama) [Ali]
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
# 5. CLAHE [Ali]
# ---------------------------------------------------------------------------
# Kural: BPM sinyali her zaman CLAHE'SİZ kareden (PreprocessedVideo.frames) çıkarılır.
# CLAHE'li kopya (frames_enhanced) yalnızca ısı haritası ve ekranda gösterim içindir. Yüzmede kullanılmaz.

CLAHE_ENABLED: dict[str, bool] = {"kalp": True, "yuzme": False}
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)

# ---------------------------------------------------------------------------
# 6. Kalp [Mustafa] — değerleri Mustafa ekler (öneriler yol haritasından, yorum satırı olarak)
# ---------------------------------------------------------------------------
# HEART_BAND_HZ = (2.0, 9.0)            # 120-540 BPM
# HEART_FILTER_ORDER = 4
# HEART_HEATMAP_SCALE = 0.25            # PreprocessedVideo karelerine göre ek küçültme (1080p'ye göre 1/8)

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

LOW_RELIABILITY_THRESHOLD: float = 0.5   # bunun altındaki kalp sonuçlarında 'elle kontrol edin' uyarısı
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
