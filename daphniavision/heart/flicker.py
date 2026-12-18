# Işık titremesinin bulunması.
# Bazı kayıtlarda görüntünün TAMAMI düzenli olarak yanıp söner (şebeke frekansı, floresan lamba veya
# sıkıştırma). Titreme kalp bölgesinde de göründüğü için kalp atımı sanılabilir: referans videolarda
# (Kontrol 13, 19, 20) bu yüzden 540 BPM ölçülüyordu. Güvenilirlik skoru bu sonuçları zaten düşük
# puanlıyordu ama nedenini söylemiyordu; buradaki kontrol nedeni açıkça bildirir.
#
# Fikir: kalp yalnız kalp bölgesinde atar. Ölçülen frekanstaki salınımın genliği kalp bölgesinin
# DIŞINDA da kalptekine yakınsa, bu kalp değil ışıktır.
# Referans videolarda ölçülen oran: titremesizlerde 0,007-0,04; Kontrol 13, 19 ve 20'de 0,38-0,44.
# Sorumlu: Kalp hattı Mustafa'nın; bu kontrolü Vahit yazdı.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daphniavision import config
from daphniavision.analysis.filtering import clean_signal
from daphniavision.schemas import AnalysisWarning, HeartSignal, Severity

PIXEL_STRIDE = 4             # parlaklık ölçülürken her yönde kaç pikselde bir örnek alınır (hız için)


@dataclass(frozen=True)
class Flicker:
    """Görüntünün tamamında görülen, kalp sanılan parlaklık salınımı."""

    freq_hz: float
    ratio: float             # kalp bölgesi dışındaki genliğin kalptekine oranı (1'e yaklaştıkça ışık)

    @property
    def bpm(self) -> float:
        """Titremenin dakikadaki tekrar sayısı."""
        return self.freq_hz * 60.0


def frame_brightness(frames: np.ndarray, roi_mask: np.ndarray | None = None) -> np.ndarray:
    """Kare başına ortalama parlaklık. roi_mask verilirse o bölgenin DIŞI ölçülür (kalp hariç).

    Büyük videolarda bütün pikselleri toplamak pahalı olduğu için PIXEL_STRIDE kadar atlanarak
    örneklenir; ortalama parlaklık için bu yeterlidir.
    """
    sample = frames[:, ::PIXEL_STRIDE, ::PIXEL_STRIDE]
    if roi_mask is None:
        return sample.reshape(len(frames), -1).mean(axis=1).astype(np.float64)
    outside = ~roi_mask[::PIXEL_STRIDE, ::PIXEL_STRIDE]
    if not outside.any():                       # kalp bütün görüntüyü kaplıyorsa dışarısı yok
        return sample.reshape(len(frames), -1).mean(axis=1).astype(np.float64)
    return sample[:, outside].mean(axis=1).astype(np.float64)


def amplitude_at(values: np.ndarray, fps: float, bpm: float) -> float:
    """Sinyalin verilen BPM'deki salınım genliği (pencereli FFT ile)."""
    x = np.asarray(values, dtype=np.float64)
    if len(x) < 4 or bpm <= 0:
        return 0.0
    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft((x - x.mean()) * window)) / (window.sum() / 2)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fps)
    k = int(np.argmin(np.abs(freqs - bpm / 60.0)))
    # Tepe komşu kutuya kaymış olabilir (çözünürlük 1/süre); en yakın üç kutunun en büyüğü alınır.
    return float(spectrum[max(0, k - 1):k + 2].max())


def detect_flicker(
    frames: np.ndarray,
    signal: HeartSignal,
    bpm: float,
    min_ratio: float | None = None,
) -> Flicker | None:
    """Ölçülen kalp hızının aslında ışık titremesi olup olmadığına bakar.

    Ölçülen frekanstaki salınımın genliği kalp bölgesinin içinde ve dışında ayrı ayrı hesaplanır.
    Dışarıdaki genlik içerdekinin config.HEART_FLICKER_MIN_RATIO katından fazlaysa salınım bütün
    görüntüdedir, yani ışıktır.

    Döndürür: titreme varsa Flicker, yoksa None.
    """
    limit = config.HEART_FLICKER_MIN_RATIO if min_ratio is None else min_ratio
    if not np.isfinite(bpm) or bpm <= 0 or len(frames) < 4:
        return None
    timestamps = np.asarray(signal.timestamps, dtype=float)
    inside = amplitude_at(clean_signal(signal.signal, timestamps, signal.fps), signal.fps, bpm)
    if inside <= 0:
        return None
    outside_values = frame_brightness(frames, signal.roi_mask)
    outside = amplitude_at(clean_signal(outside_values, timestamps, signal.fps), signal.fps, bpm)
    ratio = outside / inside
    if ratio < limit:
        return None
    return Flicker(freq_hz=bpm / 60.0, ratio=float(ratio))


def flicker_warning(flicker: Flicker | None, bpm: float) -> AnalysisWarning | None:
    """Titreme bulunduysa kullanıcıya gösterilecek uyarı; yoksa None."""
    if flicker is None:
        return None
    return AnalysisWarning(
        "illumination_flicker",
        f"Ölçülen {bpm:.0f} BPM ({flicker.freq_hz:.1f} Hz) yalnız kalp bölgesinde değil, görüntünün "
        "tamamında görülüyor. Bunun iki sebebi olabilir: ışık titremesi (floresan lamba veya şebeke "
        "frekansı) ya da kaydın sırasında kameranın oynaması/yakınlaştırılması. Sonucu kullanmadan "
        "önce videoyu izleyin; kaydı sabit ışıkla ve kameraya hiç dokunmadan tekrarlamak en "
        "güvenlisidir.",
        Severity.ERROR,
    )
