# Sinyal filtreleme.
# Yavaş parlaklık kaymasını kaldırır (detrend) ve kalp frekans bandı dışındaki
# gürültüyü Butterworth band-pass filtre ile temizler.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from daphniavision import config


def detrend(values: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Sinyaldeki doğrusal eğilimi (yavaş ışık/odak kayması) çıkarır.

    Neden: Yavaş kayma FFT'de 0 Hz civarında büyük bir tepe üretir ve filtrenin kenarlarında
    salınıma yol açar. Önce kaldırılırsa filtre daha temiz çalışır.
    Zaman ekseni olarak kare numarası değil gerçek zaman damgaları kullanılır (RSK-03).

    Döndürür: aynı uzunlukta, ortalaması ~0 ve eğimi ~0 olan dizi.
    """
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if values.shape != timestamps.shape:
        raise ValueError("values ve timestamps aynı uzunlukta olmalı")
    if len(values) < 2:
        return values - values.mean() if len(values) else values.copy()
    # En küçük kareler doğrusu: değer ≈ eğim * zaman + kesişim. Bu doğru çıkarılınca
    # geriye yalnız salınım kalır. Zaman ortalamadan çıkarılarak verilir: sayısal olarak daha kararlı.
    t = timestamps - timestamps.mean()
    slope, intercept = np.polyfit(t, values, deg=1)
    return values - (slope * t + intercept)


def bandpass(
    values: np.ndarray,
    fps: float,
    band_hz: tuple[float, float] = config.HEART_BAND_HZ,
    order: int = config.HEART_FILTER_ORDER,
) -> np.ndarray:
    """Butterworth band geçiren filtre; sıfır fazlı (scipy.signal.filtfilt veya sosfiltfilt).

    Neden sıfır fazlı: Tek yönlü filtre sinyali zamanda kaydırır; atım zamanları ve ritim
    metrikleri bozulur. İleri + geri süzme bu kaymayı sıfırlar.

    Döndürür: aynı uzunlukta dizi; band dışındaki frekanslar bastırılmış.
    """
    values = np.asarray(values, dtype=np.float64)
    low, high = band_hz
    nyquist = fps / 2.0
    if not 0 < low < high < nyquist:
        raise ValueError(
            f"Geçersiz band {band_hz} Hz: 0 < alt < üst < Nyquist ({nyquist:g} Hz, fps={fps:g}) olmalı. "
            "FPS çok düşükse kalbin üst frekansları ölçülemez (config.HEART_MIN_FPS)."
        )
    # SOS (ikinci dereceden bölümler) biçimi: aynı filtrenin katsayı (b, a) biçimine göre sayısal
    # olarak kararlı. Dar bandlarda ve yüksek derecede b, a biçimi taşma / bozulma yapabilir.
    sos = butter(order, [low, high], btype="bandpass", fs=fps, output="sos")
    # sosfiltfilt kenarları yansıtarak (padding) süzer; çok kısa sinyalde bu mümkün değil.
    min_len = 3 * (2 * len(sos) + 1)
    if len(values) <= min_len:
        raise ValueError(f"Sinyal filtrelemek için çok kısa: {len(values)} kare, en az {min_len + 1} gerekli")
    return sosfiltfilt(sos, values)


def clean_signal(values: np.ndarray, timestamps: np.ndarray, fps: float) -> np.ndarray:
    """detrend + bandpass: ham kalp sinyalini BPM ve atım tespitine hazırlar."""
    return bandpass(detrend(values, timestamps), fps)
