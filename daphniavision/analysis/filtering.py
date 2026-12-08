# Sinyal filtreleme.
# Yavaş parlaklık kaymasını kaldırır (detrend) ve kalp frekans bandı dışındaki
# gürültüyü Butterworth band-pass filtre ile temizler.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np

from daphniavision import config


def detrend(values: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Sinyaldeki doğrusal eğilimi (yavaş ışık/odak kayması) çıkarır.

    Neden: Yavaş kayma FFT'de 0 Hz civarında büyük bir tepe üretir ve filtrenin kenarlarında
    salınıma yol açar. Önce kaldırılırsa filtre daha temiz çalışır.
    Zaman ekseni olarak kare numarası değil gerçek zaman damgaları kullanılır (RSK-03).

    Döndürür: aynı uzunlukta, ortalaması ~0 ve eğimi ~0 olan dizi.
    """
    raise NotImplementedError("analysis.filtering.detrend")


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
    raise NotImplementedError("analysis.filtering.bandpass")


def clean_signal(values: np.ndarray, timestamps: np.ndarray, fps: float) -> np.ndarray:
    """detrend + bandpass: ham kalp sinyalini BPM ve atım tespitine hazırlar."""
    raise NotImplementedError("analysis.filtering.clean_signal")
