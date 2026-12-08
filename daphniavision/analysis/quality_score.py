# Sonucun güvenilirlik skoru (0-1).
# Spektral tepe keskinliği, sinyal/gürültü oranı ve video kalite bayraklarını birleştirir.
# Düşük skorlu sonuçlar sitede 'elle kontrol edin' uyarısıyla gösterilir.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np

from daphniavision import config
from daphniavision.analysis.bpm import power_spectrum

# 1) Spektral yoğunlaşma: bant içi gücün ne kadarı kalp tepesinde (temel + 2. harmonik)?
#    Tepe penceresi: her iki yanda en az bu kadar Hz (ritim düzensizliği tepeyi genişletir)...
PEAK_HALF_WIDTH_HZ = 0.1
#    ...ve en az bu kadar FFT kutusu (Hann penceresinin ana lobu ±2 kutu).
PEAK_HALF_WIDTH_BINS = 3
#    Yoğunlaşma bu orana ulaşınca spektral puan 1 olur. Saf gürültüde pencere bandın ~%5'i
#    olduğu için yoğunlaşma ~0,05; temiz kalp sinyalinde 0,8-0,9.
FULL_CONCENTRATION = 0.5

# 2) Tepe belirginliği: kalp tepesi, HEMEN ÇEVRESİNDEKİ spektruma göre ne kadar yüksek?
#    Yoğunlaşma tek başına yetmiyor: rastgele yürüyüş tipi yavaş kayma gücünü bandın alt kenarına
#    yığar ve "yoğun" görünür (ölçülen skor 0,84'e kadar). Çevreye göre oran ise onu ayırır.
#    Çevre: tepe penceresinin dışında, her yanda PEAK_RING_HZ genişliğinde halka.
PEAK_RING_HZ = 0.5
#    log10(tepe gücü / çevrenin ortanca gücü): bu aralıkta 0'dan 1'e doğrusal.
#    Ölçülen: gürültü <= 1,9; gürültülü kalp 2,2-2,65; temiz sentetik ve referans video 1/15: 2,8-3,7.
PROMINENCE_LOG10_ZERO = 1.5
PROMINENCE_LOG10_FULL = 2.5

# 3) İki BPM'in uyumu: fark bu toleransın içindeyse puan 1, dışına çıktıkça üstel azalır.
#    Tolerans = en az 3 BPM (20 sn kayıtta FFT çözünürlüğü) veya BPM'in %5'i (hızlı kalpte).
AGREEMENT_TOL_BPM = 3.0
AGREEMENT_TOL_FRACTION = 0.05


def quality_score(
    clean_values: np.ndarray,
    fps: float,
    bpm_fft: float,
    bpm_peaks: float,
    frame_ok: np.ndarray | None = None,
) -> float:
    """Sonucun ne kadar güvenilir olduğunu 0-1 arası bir sayıyla özetler.

    Birleştirilecek göstergeler (ağırlıklar tasarım kararı):
    - Spektral tepe keskinliği / SNR: kalp tepesinin gücü, banttaki toplam güce oranla ne kadar baskın
    - İki yöntemin uyumu: |bpm_fft - bpm_peaks| büyükse skor düşer
    - Video kalitesi: frame_ok içindeki False (bulanık/karanlık/kadraj dışı) karelerin oranı

    Döndürür: 0 (güvenilmez) ile 1 (çok güvenilir) arasında sayı.
    Eşik: config.HEART_QUALITY_WARN_BELOW altı sitede "elle kontrol edin" uyarısı verir.

    Birleştirme: dört puan ÇARPILIR (yoğunlaşma, tepe belirginliği, iki BPM'in uyumu, sağlam kareler). Toplansaydı biri çok kötüyken diğer ikisi skoru kurtarabilirdi
    (ör. karelerin yarısı bozuk ama spektrum temiz -> yine "güvenilir"). Çarpımda herhangi bir
    göstergenin kötü olması tek başına skoru düşürür.
    """
    return float(
        np.clip(
            spectral_score(clean_values, fps, bpm_fft)
            * prominence_score(clean_values, fps, bpm_fft)
            * agreement_score(bpm_fft, bpm_peaks)
            * frame_score(frame_ok),
            0.0,
            1.0,
        )
    )


def spectral_score(clean_values: np.ndarray, fps: float, bpm_fft: float) -> float:
    """Bant içi gücün kalp tepesinde (bpm_fft ve 2. harmoniği) toplanma oranından 0-1 puan."""
    if not np.isfinite(bpm_fft) or bpm_fft <= 0:
        return 0.0
    freqs, power = power_spectrum(clean_values, fps)
    low, high = config.HEART_BAND_HZ
    in_band = (freqs >= low) & (freqs <= high)
    total = power[in_band].sum()
    if total <= 0:
        return 0.0

    f0 = bpm_fft / 60.0
    half_width = max(PEAK_HALF_WIDTH_HZ, PEAK_HALF_WIDTH_BINS * (freqs[1] - freqs[0]))
    near_peak = in_band & ((np.abs(freqs - f0) <= half_width) | (np.abs(freqs - 2 * f0) <= half_width))
    concentration = power[near_peak].sum() / total
    return float(min(1.0, concentration / FULL_CONCENTRATION))


def prominence_score(clean_values: np.ndarray, fps: float, bpm_fft: float) -> float:
    """Kalp tepesinin yakın çevresindeki spektruma göre yüksekliğinden 0-1 puan."""
    if not np.isfinite(bpm_fft) or bpm_fft <= 0:
        return 0.0
    freqs, power = power_spectrum(clean_values, fps)
    low, high = config.HEART_BAND_HZ
    in_band = (freqs >= low) & (freqs <= high)
    f0 = bpm_fft / 60.0
    half_width = max(PEAK_HALF_WIDTH_HZ, PEAK_HALF_WIDTH_BINS * (freqs[1] - freqs[0]))
    distance = np.abs(freqs - f0)
    peak = in_band & (distance <= half_width)
    ring = (
        in_band
        & (distance > half_width)
        & (distance <= half_width + PEAK_RING_HZ)
        & (np.abs(freqs - 2 * f0) > half_width)        # 2. harmonik de kalbe ait; çevre sayılmaz
    )
    if not peak.any() or not ring.any():
        return 0.0
    floor = np.median(power[ring])
    if floor <= 0:
        return 1.0
    log_ratio = np.log10(power[peak].max() / floor)
    span = PROMINENCE_LOG10_FULL - PROMINENCE_LOG10_ZERO
    return float(np.clip((log_ratio - PROMINENCE_LOG10_ZERO) / span, 0.0, 1.0))


def agreement_score(bpm_fft: float, bpm_peaks: float) -> float:
    """FFT BPM'i ile tepe sayımı BPM'inin uyumundan 0-1 puan. Biri hesaplanamadıysa (NaN) 0."""
    if not (np.isfinite(bpm_fft) and np.isfinite(bpm_peaks)):
        return 0.0
    tol = max(AGREEMENT_TOL_BPM, AGREEMENT_TOL_FRACTION * bpm_fft)
    excess = abs(bpm_fft - bpm_peaks) - tol
    return 1.0 if excess <= 0 else float(np.exp(-excess / tol))


def frame_score(frame_ok: np.ndarray | None) -> float:
    """Sağlam karelerin oranı (Ali'nin kalite bayrakları). Bayrak yoksa 1."""
    if frame_ok is None or len(frame_ok) == 0:
        return 1.0
    return float(np.mean(frame_ok))
