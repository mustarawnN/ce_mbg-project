"""Modüller arası veri yapıları (arayüz sözleşmesi).

ExperimentMeta     : formdan girilen deney bilgileri (analiz türü, madde, doz, sıcaklık, yaş, bekleme süresi, plaka şeması...).
VideoInfo          : ffprobe/OpenCV ile okunan video bilgisi (FPS, kare sayısı, süre, çözünürlük, codec, VFR).
PreprocessedVideo  : Ali -> Vahit (yüzme) ve Mustafa (kalp)
                     (sabitlenmiş kareler, isteğe bağlı CLAHE'li kareler, FPS, kare zaman damgaları, kalite bayrakları,
                     sabitleme kaymaları).

ÖN İŞLEME KURALLARI (ekip kararı):
  - Kareler 0,5 ölçekte okunur ve diskte np.memmap olarak tutulur; hatlar normal NumPy dizisi gibi kullanır.
    Kareleri DEĞİŞTİRMEYİN (yerinde yazmayın); kopya gerekiyorsa np.array(video.frames[a:b]) kullanın.
  - Zaman damgaları okunan dosyanın kendisinden alınır (ffprobe); sabit FPS varsayılmaz.
  - Sabitleme yalnızca GLOBALdir (tüm kare birlikte kaydırılır/döndürülür).
  - BPM sinyali her zaman `frames` (CLAHE'siz) alanından çıkarılır.
    Isı haritası ve ekranda gösterim `frames_enhanced` alanını kullanır; None ise `frames` kullanılır.
  - Piksel ölçüleri `scale` ve `crop` ile orijinal çözünürlüğe çevrilir (bkz. PreprocessedVideo.to_original_px).

Yüzme analizi (Vahit):
  WellLayout        : 24 kuyucuğun etiketi A1..D6, merkezi, yarıçapı, maskesi, piksel/mm ölçeği.
  Trajectory        : kuyucuk başına kare kare centroid koordinatları, zaman damgaları, takip oranı.
  LocomotionMetrics : Vahit -> site/rapor (kuyucuk başına hız mm/s, mesafe mm, donma süresi s, hareketsizlik bayrağı).

Kalp analizi (Mustafa):
  HeartSignal       : kalp sinyali, ROI maskesi, ısı haritası.
  HeartMetrics      : Mustafa -> site/rapor (BPM, atım sayısı, ritim metrikleri, güvenilirlik).

GroupComparison : Vahit -> site/rapor (grup ortalamaları, yüzde değişim, test sonucu, EC50 ve eğri).
LineOutput      : bir hattın (yüzme/kalp) analyze() fonksiyonunun pipeline'a döndürdüğü paket.
AnalysisResult  : tek bir videonun tüm analiz sonucu (türüne göre HeartMetrics veya LocomotionMetrics listesi).

Hat tiplerindeki (WellLayout, Trajectory, LocomotionMetrics, HeartSignal, HeartMetrics, GroupComparison)
alanlar TASLAKTIR; hat sahipleri (Vahit, Mustafa) önerir, Ali bu dosyaya işler.
Bu dosya değiştirilmeden önce ekiple konuşulmalı; herkesin kodu buna bağlıdır.
Kural: alan EKLEMEK serbesttir; alan adını DEĞİŞTİRMEK veya SİLMEK ekip kararı gerektirir.

Sorumlu: Ali
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np

from daphniavision import config

# ---------------------------------------------------------------------------
# Sabitler ve sayımlar (enum)
# ---------------------------------------------------------------------------

PLATE_ROWS: str = "ABCD"
PLATE_COLS: int = 6
WELL_LABELS: tuple[str, ...] = tuple(f"{r}{c}" for r in PLATE_ROWS for c in range(1, PLATE_COLS + 1))
"""24 kuyucuklu plakanın etiketleri: A1..A6, B1..B6, C1..C6, D1..D6."""


class AnalysisType(str, Enum):
    """Analiz türü. Değerler veritabanında ve URL'lerde bu metinlerle tutulur."""

    SWIMMING = "yuzme"
    HEART = "kalp"


class RunStatus(str, Enum):
    """Bir analiz çalıştırmasının (run) durumu."""

    PENDING = "beklemede"
    RUNNING = "calisiyor"
    DONE = "tamamlandi"
    FAILED = "hata"


class Severity(str, Enum):
    """Uyarı önem derecesi. Arayüz bunu renk/ikon seçiminde kullanır."""

    INFO = "bilgi"
    WARNING = "uyari"
    ERROR = "hata"


ProgressCallback = Callable[[float, str], None]
"""İlerleme bildirimi: progress(oran, asama_adi). Oran 0.0-1.0 arasıdır."""

HEART_ARTIFACT_KEYS: tuple[str, ...] = (
    "signal",           # (n,) ham kalp sinyali
    "timestamps",       # (n,) saniye
    "signal_clean",     # (n,) trend kaldırılmış ve band geçiren filtreden geçmiş sinyal
    "beat_times",       # (k,) her atımın zamanı, saniye
    "spectrum_freqs",   # (m,) Hz
    "spectrum_power",   # (m,)
    "roi_mask",         # (H, W) bool, PreprocessedVideo kare boyutunda
    "heatmap",          # (h', w') ısı haritası (otomatik ROI'de)
    "reference_frame",  # (H, W) uint8 ortalama kare; ROI bunun üstüne çizilir
)
"""Kalp hattının (heart.analyze) LineOutput.artifacts içinde döndürdüğü anahtar adları.
Sonuç sayfası ve PDF bunlara güvenir; adlar heart/__init__.py ile aynı tutulmalı."""

PREPROCESS_ARTIFACT_KEYS: tuple[str, ...] = (
    "pre_timestamps",   # (n,) kare zaman damgaları
    "pre_motion",       # (n, 3) sabitleme kaymaları dx, dy (piksel), açı (derece)
    "pre_bad_frames",   # (n,) bool, herhangi bir kalite bayrağı True olan kareler
)
"""Pipeline'ın ön işleme çıktısından run klasörüne kendiliğinden yazdığı artefaktlar."""


# ---------------------------------------------------------------------------
# Ortak yapılar
# ---------------------------------------------------------------------------


@dataclass
class AnalysisWarning:
    """Kullanıcıya gösterilecek tek bir uyarı.

    code    : makinece okunabilir kısa kod (ör. "low_fps", "low_reliability", "well_not_found").
    message : kullanıcıya gösterilecek Türkçe metin.
    """

    code: str
    message: str
    severity: Severity = Severity.WARNING

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "severity": self.severity.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AnalysisWarning:
        return cls(code=d["code"], message=d["message"], severity=Severity(d.get("severity", "uyari")))


@dataclass
class WellAssignment:
    """Plaka şemasında tek bir kuyucuğun hangi gruba/doza ait olduğu."""

    group: str = ""
    dose: float | None = None
    is_control: bool = False
    empty: bool = False
    """Kuyucukta canlı yoksa True (ör. boş plaka doğrulama videoları)."""


@dataclass
class ExperimentMeta:
    """Video yükleme formundan gelen deney bilgileri.

    Kalp videosunda doz video düzeyindedir (dose, is_control).
    Yüzme videosunda doz kuyucuk düzeyindedir (plate_map); dose/is_control boş bırakılabilir.
    """

    analysis_type: AnalysisType
    substance: str
    series_name: str = ""
    dose: float | None = None
    dose_unit: str = "mg/L"
    is_control: bool = False
    temperature_c: float | None = None
    age_days: float | None = None
    body_length_mm: float | None = None
    fixation_method: str = ""
    wait_time_min: float | None = None
    notes: str = ""
    plate_map: dict[str, WellAssignment] = field(default_factory=dict)

    def validate(self) -> list[str]:
        """Formdaki eksik/hatalı alanları Türkçe mesaj listesi olarak döndürür (boş liste = geçerli)."""
        problems: list[str] = []
        if not self.substance.strip() and not self.is_control:
            problems.append("Madde adı boş bırakılamaz (kontrol grubu değilse).")
        if self.analysis_type is AnalysisType.HEART:
            if not self.is_control and self.dose is None:
                problems.append("Kalp videosu için doz girilmeli veya 'kontrol' işaretlenmeli.")
        if self.analysis_type is AnalysisType.SWIMMING:
            unknown = set(self.plate_map) - set(WELL_LABELS)
            if unknown:
                problems.append(f"Plaka şemasında geçersiz kuyucuk etiketleri: {sorted(unknown)}")
            missing = [w for w in WELL_LABELS if w not in self.plate_map]
            if missing:
                problems.append(f"Plaka şemasında eksik kuyucuklar: {', '.join(missing)}")
            for label, wa in self.plate_map.items():
                if wa.empty:
                    continue
                if not wa.is_control and wa.dose is None:
                    problems.append(f"{label}: doz girilmeli veya 'kontrol' işaretlenmeli.")
        for name in ("dose", "age_days", "body_length_mm", "wait_time_min"):
            value = getattr(self, name)
            if value is not None and value < 0:
                problems.append(f"{name} negatif olamaz.")
        return problems

    def to_dict(self) -> dict[str, Any]:
        """JSON'a yazılabilir sözlük (veritabanındaki meta_json sütunu için)."""
        d = asdict(self)
        d["analysis_type"] = self.analysis_type.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExperimentMeta:
        d = dict(d)
        d["analysis_type"] = AnalysisType(d["analysis_type"])
        d["plate_map"] = {k: WellAssignment(**v) for k, v in (d.get("plate_map") or {}).items()}
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Overrides:
    """Kullanıcının sitede yaptığı elle düzeltmeler; yeniden analizde pipeline.run()'a verilir."""

    roi_mask: np.ndarray | None = None
    """Kalp: kullanıcının çizdiği ROI maskesi (bool, H x W; PreprocessedVideo karelerinin boyutunda)."""
    plate_corners: list[tuple[float, float]] | None = None
    """Yüzme: plakanın 4 köşesi (sol-üst, sağ-üst, sağ-alt, sol-alt), piksel (x, y)."""
    extra: dict[str, Any] = field(default_factory=dict)
    """Hatların ek ayarları (ör. eşik değişikliği). Anahtar adlarını hat sahibi belirler."""

    def to_dict(self) -> dict[str, Any]:
        """JSON'a yazılabilir özet. ROI maskesi büyük olduğu için JSON'a değil, artefakt dosyasına yazılır."""
        return {
            "has_roi_mask": self.roi_mask is not None,
            "plate_corners": self.plate_corners,
            "extra": self.extra,
        }


# ---------------------------------------------------------------------------
# Ön işleme çıktısı (Ali -> Vahit, Mustafa)
# ---------------------------------------------------------------------------


@dataclass
class VideoInfo:
    """Bir video dosyasının teknik bilgisi (preprocessing.video_io.probe).

    width/height ekranda görünen yöndedir (telefonun döndürme bilgisi uygulanmış).
    frame_times: ffprobe'dan okunan, sıralanmış kare zamanları (saniye, ilk kare 0); okunamazsa None.
    """

    path: str
    fps: float
    n_frames: int
    duration_s: float
    width: int
    height: int
    codec: str = ""
    rotation: int = 0
    is_vfr: bool = False
    frame_interval_cv: float | None = None
    """Kare aralıklarının değişkenlik katsayısı (std/ortalama); VFR tespitinde kullanılır."""
    source: str = "ffprobe"
    """Bilginin nereden okunduğu: 'ffprobe' veya 'opencv' (FFmpeg kurulu değilse)."""
    frame_times: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON'a yazılabilir özet (frame_times hariç)."""
        return {
            "path": self.path, "fps": self.fps, "n_frames": self.n_frames, "duration_s": self.duration_s,
            "width": self.width, "height": self.height, "codec": self.codec, "rotation": self.rotation,
            "is_vfr": self.is_vfr, "frame_interval_cv": self.frame_interval_cv, "source": self.source,
        }



@dataclass
class QualityFlags:
    """Kare başına kalite bayrakları ve video geneli uyarılar.

    Her dizi (n_frames,) boyutunda bool'dur; True = sorunlu kare.
    """

    blurry: np.ndarray
    too_dark: np.ndarray
    too_bright: np.ndarray
    out_of_frame: np.ndarray
    """Sabitleme kayması çok büyük ya da kare hizalanamadı (canlı/plaka kadrajdan kaçmış olabilir)."""
    warnings: list[AnalysisWarning] = field(default_factory=list)
    sharpness: np.ndarray | None = None
    """(n,) kare başına Laplace varyansı (netlik); güvenilirlik skorunda kullanılabilir."""
    brightness: np.ndarray | None = None
    """(n,) kare başına ortalama parlaklık (0-255)."""

    @property
    def bad_frames(self) -> np.ndarray:
        """Herhangi bir bayrağı True olan kareler."""
        return self.blurry | self.too_dark | self.too_bright | self.out_of_frame

    @property
    def good_ratio(self) -> float:
        n = len(self.blurry)
        return float(1.0 - self.bad_frames.sum() / n) if n else 0.0

    @classmethod
    def all_good(cls, n_frames: int) -> QualityFlags:
        """Kalite kontrolü yapılmadığında kullanılan 'hepsi iyi' bayrakları."""
        z = np.zeros(n_frames, dtype=bool)
        return cls(blurry=z.copy(), too_dark=z.copy(), too_bright=z.copy(), out_of_frame=z.copy())


@dataclass
class PreprocessedVideo:
    """Ön işlemeden geçmiş video.

    frames            : (n_frames, H, W) uint8 gri tonlu, global olarak sabitlenmiş, CLAHE UYGULANMAMIŞ kareler.
                        Genelde diskteki bir np.memmap'tir (salt okunur kabul edin). Kalp sinyali (BPM) bundan çıkarılır.
    frames_enhanced   : aynı boyutta CLAHE'li kareler veya None (yalnızca kalpte, ayar açıksa dolar).
                        Isı haritası ve ekranda gösterim için.
    timestamps        : (n_frames,) float64, her karenin GERÇEK zamanı (saniye, ilk kare 0). Sabit FPS varsayılmaz.
    fps               : nominal kare hızı (ffprobe).
    scale             : okumada uygulanan küçültme oranı (1.0 = orijinal). Piksel ölçüleri bu boyuttadır.
    crop              : okumada uygulanan kırpma (x, y, w, h), orijinal piksel cinsinden; yoksa None.
    original_size     : orijinal çözünürlük (genişlik, yükseklik).
    is_vfr            : kaynak video değişken kare hızlı mı (öyleyse FFmpeg ile sabit FPS'e çevrilip okunmuştur).
    motion            : (n_frames, 3) float32 sabitleme kaymaları: dx, dy (piksel, `frames` ölçeğinde), açı (derece).
                        Sabitleme kapalıysa None.
    source_path       : kullanıcının yüklediği orijinal dosya.
    read_path         : karelerin gerçekten okunduğu dosya (normalize edildiyse data/processed/normalized/...).
    info              : kaynak videonun VideoInfo bilgisi.
    settings          : kullanılan ön işleme ayarları (tekrarlanabilirlik için run klasörüne yazılır).
    temp_files        : np.memmap kare dosyaları; pipeline run bitince preprocessing.release() ile siler.
    """

    frames: np.ndarray
    timestamps: np.ndarray
    fps: float
    original_size: tuple[int, int]
    source_path: str = ""
    scale: float = 1.0
    crop: tuple[int, int, int, int] | None = None
    is_vfr: bool = False
    frames_enhanced: np.ndarray | None = None
    quality: QualityFlags | None = None
    motion: np.ndarray | None = None
    read_path: str = ""
    info: VideoInfo | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    temp_files: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.frames.ndim != 3:
            raise ValueError(f"frames (n, H, W) olmalı, gelen boyut: {self.frames.shape}")
        n = self.frames.shape[0]
        if self.timestamps.shape != (n,):
            raise ValueError(f"timestamps uzunluğu ({self.timestamps.shape}) kare sayısıyla ({n}) aynı olmalı")
        if self.frames_enhanced is not None and self.frames_enhanced.shape != self.frames.shape:
            raise ValueError("frames_enhanced, frames ile aynı boyutta olmalı")
        if self.quality is not None and len(self.quality.blurry) != n:
            raise ValueError("kalite bayrakları kare sayısıyla aynı uzunlukta olmalı")
        if self.motion is not None and self.motion.shape != (n, 3):
            raise ValueError(f"motion (n, 3) olmalı, gelen boyut: {self.motion.shape}")

    def to_original_px(self, x: float, y: float) -> tuple[float, float]:
        """`frames` koordinatındaki bir noktayı orijinal video piksel koordinatına çevirir."""
        ox, oy = (self.crop[0], self.crop[1]) if self.crop else (0, 0)
        return ox + x / self.scale, oy + y / self.scale

    @property
    def enhanced_or_raw(self) -> np.ndarray:
        """Isı haritası/gösterim için: CLAHE'li kareler varsa onlar, yoksa ham kareler."""
        return self.frames_enhanced if self.frames_enhanced is not None else self.frames

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def duration_s(self) -> float:
        """İlk ve son kare arasındaki gerçek süre (+ bir kare süresi)."""
        if self.n_frames == 0:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0] + 1.0 / self.fps)

    @property
    def frame_size(self) -> tuple[int, int]:
        """Karelerin (genişlik, yükseklik) boyutu (küçültme/kırpma sonrası)."""
        return int(self.frames.shape[2]), int(self.frames.shape[1])


# ---------------------------------------------------------------------------
# Yüzme hattı (Vahit) — TASLAK alanlar
# ---------------------------------------------------------------------------


@dataclass
class WellLayout:
    """Tek bir kuyucuğun geometrisi (PreprocessedVideo kare koordinatlarında)."""

    label: str
    center: tuple[float, float]
    radius_px: float
    px_per_mm: float
    mask: np.ndarray | None = None
    """Kenar maskesi uygulanmış analiz alanı (bool, H x W) veya None."""


@dataclass
class Trajectory:
    """Bir kuyucuktaki canlının yörüngesi."""

    well_label: str
    xy: np.ndarray
    """(n_frames, 2) piksel koordinatları; bulunamayan karelerde NaN."""
    timestamps: np.ndarray
    tracking_ratio: float
    """Bulunan kare / toplam kare (0-1)."""


@dataclass
class LocomotionMetrics:
    """Kuyucuk başına yüzme metrikleri (well_results tablosuna bir satır)."""

    well_label: str
    mean_speed_mm_s: float | None
    max_speed_mm_s: float | None
    distance_mm: float | None
    freeze_time_s: float | None
    immobile: bool
    tracking_ratio: float
    group: str = ""
    dose: float | None = None
    is_control: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Kalp hattı (Mustafa) — TASLAK alanlar
# ---------------------------------------------------------------------------


@dataclass
class HeartSignal:
    """Görüntü tarafından (heart/) sinyal tarafına (analysis/) geçen kalp sinyali."""

    signal: np.ndarray
    """(n,) float64 ham sinyal; PreprocessedVideo.frames (CLAHE'siz) karelerinden çıkarılır."""
    timestamps: np.ndarray
    """(n,) saniye; PreprocessedVideo.timestamps ile aynı."""
    roi_mask: np.ndarray
    """(H, W) bool, PreprocessedVideo kare boyutunda."""
    method: str = "mean_intensity"
    """Sinyalin çıkarıldığı yöntem: 'mean_intensity' veya 'optical_flow' ('frame_diff' kaldırıldı)."""
    heatmap: np.ndarray | None = None
    snr: float | None = None
    # --- Kalp hattının eklediği alanlar ---
    fps: float | None = None
    """Nominal kare hızı. Verilmezse zaman damgalarından (ortanca kare aralığı) hesaplanır."""
    valid: np.ndarray | None = None
    """(n,) bool; False = o karedeki değer güvenilmez (ön işlemenin kalite bayraklarından)."""
    roi_source: str = "auto"
    """'auto' (ısı haritasından) veya 'manual' (kullanıcı çizdi)."""
    # --- Ön işleme tarafının eklediği alan ---
    heatmap_scale: float = 1.0
    """Isı haritasının PreprocessedVideo karelerine göre ölçeği (ör. 1/HEATMAP_DOWNSCALE)."""

    def __post_init__(self) -> None:
        if self.signal.ndim != 1 or self.timestamps.shape != self.signal.shape:
            raise ValueError("signal ve timestamps aynı uzunlukta 1 boyutlu diziler olmalı")
        if len(self.timestamps) > 1 and not np.all(np.diff(self.timestamps) > 0):
            raise ValueError("timestamps kesin artan olmalı")
        if self.valid is not None and self.valid.shape != self.signal.shape:
            raise ValueError("valid, signal ile aynı uzunlukta olmalı")
        if self.roi_mask.ndim != 2 or not self.roi_mask.any():
            raise ValueError("roi_mask 2 boyutlu ve boş olmayan bir maske olmalı")
        if self.fps is None:
            if len(self.timestamps) < 2:
                raise ValueError("fps verilmedi ve zaman damgalarından hesaplanamıyor")
            self.fps = float(1.0 / np.median(np.diff(self.timestamps)))
        if self.fps <= 0:
            raise ValueError("fps pozitif olmalı")

    @property
    def duration_s(self) -> float:
        """İlk ve son örnek arasındaki gerçek süre (+ bir kare süresi)."""
        if len(self.timestamps) < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0] + 1.0 / self.fps)


@dataclass
class HeartMetrics:
    """Tek bir kalp videosunun metrikleri (heart_results tablosuna bir satır).

    Veritabanına yalnızca skaler alanlar yazılır (storage/db.py: HEART_DB_FIELDS); beat_times ve
    warnings yazılmaz. Diziler (sinyal, spektrum...) LineOutput.artifacts'a HEART_ARTIFACT_KEYS adlarıyla konur.
    """

    bpm: float | None
    """FFT/Welch spektrumunun en güçlü tepesinden bulunan BPM."""
    beat_count: int | None
    ibi_mean_s: float | None = None
    ibi_sd_s: float | None = None
    ibi_cv: float | None = None
    rmssd_s: float | None = None
    pause_count: int | None = None
    """Kalbin gerçekten atlaması (uzun aralık)."""
    missed_beat_count: int = 0
    """Sinyalde tepesi olduğu hâlde atım listesine girmemiş atım sayısı (tespit hatası)."""
    reliability: float | None = None
    """Güvenilirlik skoru (0-1)."""
    method: str = ""
    # --- Kalp hattının eklediği alanlar (sonuç sayfası ve rapor için) ---
    bpm_fft: float | None = None
    """Frekans analizinden (FFT) BPM. 'bpm' alanı buna eşittir."""
    bpm_peaks: float | None = None
    """Atım sayımından BPM (karşılaştırma için). Atım bulunamazsa NaN."""
    beat_times: np.ndarray | None = None
    """(atım,) her atımın zamanı, saniye. Dizi olduğu için veritabanına yazılmaz."""
    duration_s: float | None = None
    """Analiz edilen süre, saniye."""
    warnings: list[AnalysisWarning] = field(default_factory=list)
    """Kalp hattının uyarıları; heart.analyze() bunları LineOutput.warnings'e aktarır. Veritabanına yazılmaz."""
    # --- Ön işleme tarafının eklediği alanlar (isteğe bağlı; kalp hattı doldurabilir) ---
    peak_freq_hz: float | None = None
    """Spektrumdaki en güçlü tepenin frekansı (Hz)."""
    snr: float | None = None
    roi_source: str = ""
    """'auto' veya 'manual'."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def bpm_disagreement(self) -> float:
        """FFT ile atım sayımı arasındaki fark (BPM). Büyükse sonuç şüphelidir."""
        if self.bpm_fft is None or self.bpm_peaks is None:
            return float("nan")
        return abs(self.bpm_fft - self.bpm_peaks)

    @property
    def needs_manual_check(self) -> bool:
        """Güvenilirlik eşiğin altındaysa (veya yoksa) sitede 'elle kontrol edin' uyarısı gösterilir."""
        return self.reliability is None or self.reliability < config.HEART_QUALITY_WARN_BELOW


# ---------------------------------------------------------------------------
# Grup karşılaştırma (Vahit) — TASLAK alanlar
# ---------------------------------------------------------------------------


@dataclass
class GroupSummary:
    """Bir doz grubunun özet istatistiği."""

    group: str
    dose: float | None
    is_control: bool
    n: int
    mean: float
    sd: float
    pct_change_vs_control: float | None = None
    p_vs_control: float | None = None
    """Bu grubun kontrolle karşılaştırılmasının p değeri (kontrolün kendisinde None)."""


@dataclass
class GroupComparison:
    """Bir metrik için kontrol-doz karşılaştırması ve doz-yanıt sonucu."""

    metric: str
    """Karşılaştırılan metrik (ör. 'bpm', 'mean_speed_mm_s', 'immobile_ratio')."""
    unit_of_observation: str
    """'video' (kalp) veya 'well' (yüzme)."""
    groups: list[GroupSummary]
    test_name: str = ""
    p_value: float | None = None
    ec50: float | None = None
    ec50_ci: tuple[float, float] | None = None
    curve_doses: np.ndarray | None = None
    curve_response: np.ndarray | None = None
    warnings: list[AnalysisWarning] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Hat -> pipeline ve pipeline -> site/rapor
# ---------------------------------------------------------------------------


@dataclass
class LineOutput:
    """Bir hattın analyze() fonksiyonunun döndürdüğü paket.

    Hat giriş fonksiyonu sözleşmesi:
        daphniavision.swimming.analyze(video, meta, overrides, progress) -> LineOutput
        daphniavision.heart.analyze(video, meta, overrides, progress) -> LineOutput

    artifacts: sonuç sayfası ve rapor için saklanacak diziler (ör. 'heatmap', 'roi_mask', 'signal',
               'trajectories_A1'...). Pipeline bunları run klasörüne .npz olarak yazar.
    """

    heart: HeartMetrics | None = None
    wells: list[LocomotionMetrics] = field(default_factory=list)
    warnings: list[AnalysisWarning] = field(default_factory=list)
    artifacts: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class AnalysisResult:
    """Tek bir videonun tüm analiz sonucu.

    analysis_type HEART ise heart dolu, wells boştur; SWIMMING ise tersi.
    """

    run_id: str
    analysis_type: AnalysisType
    meta: ExperimentMeta
    status: RunStatus = RunStatus.DONE
    video_id: int | None = None
    heart: HeartMetrics | None = None
    wells: list[LocomotionMetrics] = field(default_factory=list)
    warnings: list[AnalysisWarning] = field(default_factory=list)
    artifacts_dir: str | None = None
    """Dizi artefaktlarının (.npz) bulunduğu klasör."""
    processing_time_s: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.meta.analysis_type is not self.analysis_type:
            raise ValueError("AnalysisResult.analysis_type ile meta.analysis_type aynı olmalı")
        if self.status is RunStatus.DONE:
            if self.analysis_type is AnalysisType.HEART and self.wells:
                raise ValueError("Kalp sonucunda kuyucuk (wells) verisi olamaz")
            if self.analysis_type is AnalysisType.SWIMMING and self.heart is not None:
                raise ValueError("Yüzme sonucunda kalp (heart) verisi olamaz")

    @property
    def low_reliability(self) -> bool:
        """Sitede 'elle kontrol edin' uyarısı gösterilmeli mi (eşik: config.LOW_RELIABILITY_THRESHOLD)."""
        if self.heart is not None and self.heart.reliability is not None:
            return self.heart.reliability < config.LOW_RELIABILITY_THRESHOLD
        return False
