# Modüller arası veri yapıları (arayüz sözleşmesi).
# ExperimentMeta: formdan girilen deney bilgileri (analiz türü: yüzme/kalp, madde, doz, sıcaklık, yaş, bekleme süresi...).
# PreprocessedVideo: ön işleme -> yüzme ve kalp hatları
#                    (sabitlenmiş kareler, FPS, kare zaman damgaları, kalite bayrakları).
#
# Yüzme analizi:
# WellLayout: 24 kuyucuğun etiketi A1..D6, merkezi, yarıçapı, maskesi, piksel/mm ölçeği.
# Trajectory: kuyucuk başına kare kare centroid koordinatları, zaman damgaları, takip oranı.
# LocomotionMetrics: site/rapor için kuyucuk başına hız mm/s, mesafe mm, donma süresi s, hareketsizlik bayrağı.
#
# Kalp analizi:
# HeartSignal: kalp sinyali, ROI maskesi, ısı haritası (görüntü tarafı -> sinyal tarafı).
# HeartMetrics: BPM, atım sayısı, ritim metrikleri, güvenilirlik (sinyal tarafı -> site/rapor).
#
# GroupComparison: site/rapor için grup ortalamaları, yüzde değişim, test sonucu, EC50 ve eğri.
# AnalysisResult: tek bir videonun tüm analiz sonucu (türüne göre HeartMetrics veya LocomotionMetrics listesi).
# Bu dosya değiştirilmeden önce ekiple konuşulmalı; herkesin kodu buna bağlıdır.
# Sorumlu: Ali
#
# DURUM: Aşağıdaki PreprocessedVideo, HeartSignal, RhythmMetrics ve HeartMetrics kalp hattı
# tarafından yazılmış TASLAKLARDIR. Ali ile netleştirilecek (docs/kalp_kismi_icin_gerekenler.txt).

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from daphniavision import config


def _check_1d(name: str, arr: np.ndarray, length: int | None = None) -> None:
    """Dizinin 1 boyutlu olduğunu ve (verildiyse) beklenen uzunlukta olduğunu kontrol eder."""
    if arr.ndim != 1:
        raise ValueError(f"{name} 1 boyutlu olmalı, boyutu {arr.shape}")
    if length is not None and len(arr) != length:
        raise ValueError(f"{name} uzunluğu {len(arr)}, beklenen {length}")


def _check_increasing(name: str, arr: np.ndarray) -> None:
    """Zaman damgalarının kesin artan olduğunu kontrol eder (aynı an iki kez olamaz, zaman geri gidemez)."""
    if len(arr) > 1 and not np.all(np.diff(arr) > 0):
        raise ValueError(f"{name} kesin artan olmalı")


# ---------------------------------------------------------------------------
# ÖN İŞLEME ÇIKTISI (TASLAK — Ali ile netleşecek)
# ---------------------------------------------------------------------------

@dataclass
class PreprocessedVideo:
    """Ön işlemeden geçmiş video: analiz hatlarının ortak girdisi."""

    frames: np.ndarray            # (kare, yükseklik, genişlik), gri tonlu
    timestamps: np.ndarray        # (kare,) her karenin gerçek zamanı, saniye (RSK-03)
    fps: float                    # nominal kare hızı
    source_path: str = ""         # orijinal video dosyası
    downscale: int = 1            # kareler kaç kat küçültüldü (1 = küçültülmedi)
    frame_ok: np.ndarray | None = None  # (kare,) bool; False = bulanık/karanlık/kadraj dışı
    warnings: list[str] = field(default_factory=list)  # video düzeyi uyarılar (düşük FPS, kısa kayıt...)

    def __post_init__(self) -> None:
        if self.frames.ndim != 3:
            raise ValueError(f"frames (kare, yükseklik, genişlik) olmalı, boyutu {self.frames.shape}")
        n = self.frames.shape[0]
        _check_1d("timestamps", self.timestamps, n)
        _check_increasing("timestamps", self.timestamps)
        if self.frame_ok is not None:
            _check_1d("frame_ok", self.frame_ok, n)
        if self.fps <= 0:
            raise ValueError("fps pozitif olmalı")

    @property
    def n_frames(self) -> int:
        return self.frames.shape[0]

    @property
    def duration_s(self) -> float:
        """Gerçek süre: ilk ve son kare arası + bir kare süresi."""
        if self.n_frames < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0] + 1.0 / self.fps)


# ---------------------------------------------------------------------------
# KALP HATTI (TASLAK)
# ---------------------------------------------------------------------------

@dataclass
class HeartSignal:
    """Görüntü tarafından sinyal tarafına geçen paket: kalp bölgesinin zaman sinyali."""

    values: np.ndarray            # (kare,) kalp bölgesinin sinyali (ör. ortalama parlaklık)
    timestamps: np.ndarray        # (kare,) saniye; values ile aynı uzunlukta
    fps: float                    # nominal kare hızı
    roi_mask: np.ndarray          # (yükseklik, genişlik) bool; kalp bölgesi, kare çözünürlüğünde
    method: str = "mean_intensity"  # "mean_intensity" | "optical_flow" (bkz. heart/signal_extract.py)
    roi_source: str = "auto"      # "auto" (ısı haritası) | "manual" (kullanıcı çizdi)
    heatmap: np.ndarray | None = None   # (y, x) kalp bandı enerji oranı 0-1; gösterim için
    valid: np.ndarray | None = None     # (kare,) bool; False = bu karedeki değer güvenilmez
    snr: float | None = None      # sinyal/gürültü oranı (yöntem seçiminde kullanıldı)

    def __post_init__(self) -> None:
        _check_1d("values", self.values)
        _check_1d("timestamps", self.timestamps, len(self.values))
        _check_increasing("timestamps", self.timestamps)
        if self.valid is not None:
            _check_1d("valid", self.valid, len(self.values))
        if self.roi_mask.ndim != 2 or self.roi_mask.dtype != bool:
            raise ValueError("roi_mask 2 boyutlu bool dizi olmalı")
        if not self.roi_mask.any():
            raise ValueError("roi_mask boş: kalp bölgesi seçilmemiş")
        if self.fps <= 0:
            raise ValueError("fps pozitif olmalı")

    @property
    def duration_s(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0] + 1.0 / self.fps)


@dataclass
class RhythmMetrics:
    """Atımlar arası sürelerden (IBI: inter-beat interval) hesaplanan ritim düzeni."""

    mean_ibi_s: float             # ortalama atım aralığı (s)
    sd_ibi_s: float               # standart sapma (s)
    cv: float                     # değişkenlik katsayısı = sd / ortalama (birimsiz)
    rmssd_s: float                # ardışık farkların karelerinin ortalamasının karekökü (s)
    pause_count: int              # duraksama / atlanan atım sayısı (config.RHYTHM_PAUSE_FACTOR)


@dataclass
class HeartMetrics:
    """Sinyal tarafının sonucu: site, veritabanı ve PDF rapor bunu kullanır."""

    bpm_fft: float                # FFT tepesinden BPM (ana sonuç)
    bpm_peaks: float              # tepe sayımından BPM (karşılaştırma için)
    beat_count: int               # analiz süresindeki atım sayısı
    beat_times: np.ndarray        # (atım,) her atımın zamanı, saniye
    duration_s: float             # analiz edilen süre
    quality_score: float          # 0-1 güvenilirlik
    rhythm: RhythmMetrics | None = None  # en az 3 atım yoksa hesaplanamaz
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _check_1d("beat_times", self.beat_times)
        if len(self.beat_times) != self.beat_count:
            raise ValueError("beat_count, beat_times uzunluğuyla aynı olmalı")
        if not 0.0 <= self.quality_score <= 1.0:
            raise ValueError("quality_score 0 ile 1 arasında olmalı")

    @property
    def bpm(self) -> float:
        """Sitede gösterilen BPM."""
        return self.bpm_fft

    @property
    def bpm_disagreement(self) -> float:
        """İki yöntemin farkı (BPM). Büyükse sonuç şüphelidir."""
        return abs(self.bpm_fft - self.bpm_peaks)

    @property
    def needs_manual_check(self) -> bool:
        """Güvenilirlik eşiğin altındaysa sitede 'elle kontrol edin' uyarısı gösterilir."""
        return self.quality_score < config.HEART_QUALITY_WARN_BELOW
