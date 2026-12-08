# BPM ve atım tespiti.
# Güç spektrumunu (FFT/Welch) hesaplar, en güçlü tepeden dakikadaki atım sayısını (BPM) bulur.
# find_peaks ile her atımın zamanını ve toplam atım sayısını çıkarır.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np

from daphniavision import config


def power_spectrum(values: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Sinyalin güç spektrumu (pencereli FFT).

    Döndürür: (frekanslar_hz, güç). İki dizi aynı uzunlukta; sonuç sayfasında grafik olarak da çizilir.
    """
    raise NotImplementedError("analysis.bpm.power_spectrum")


def estimate_bpm_fft(
    values: np.ndarray,
    fps: float,
    band_hz: tuple[float, float] = config.HEART_BAND_HZ,
) -> float:
    """Kalp bandındaki en güçlü spektral tepeden BPM.

    Dikkat edilecekler:
    - Çözünürlük = 1 / süre (66,7 sn -> 0,9 BPM; 20 sn -> 3 BPM). Tepenin iki komşusuyla
      parabolik ara değerleme yapılırsa daha hassas sonuç bulunur.
    - Harmonik tuzağı: gerçek kalp sinyali saf sinüs değildir, 2 kat frekansta da tepe vardır
      (referans videoda görüldü). Harmonik temel tepeden güçlü olsa bile TEMEL frekans döndürülmeli.

    Döndürür: BPM (dakikadaki atım).
    """
    raise NotImplementedError("analysis.bpm.estimate_bpm_fft")


def detect_beats(values: np.ndarray, timestamps: np.ndarray, bpm: float) -> np.ndarray:
    """Temizlenmiş sinyaldeki tepelerden her atımın zamanını bulur (scipy.signal.find_peaks).

    `bpm` (FFT sonucu) tepeler arası asgari mesafeyi belirlemek için kullanılır: iki atım
    beklenen aralığın ~yarısından daha yakın olamaz. Böylece gürültü tepecikleri atım sayılmaz.

    İpucu (testlerin deneme koduyla doğrulanması sırasında öğrenildi): Atlanan atımın yanında
    gürültü küçük bir tepe oluşturabilir. Yalnızca mesafe şartı bunu elemiyor; tepenin YÜKSEKLİĞİ
    tipik atım tepesinin (ör. tepe yüksekliklerinin ortancasının) yarısından azsa atım sayılmamalı.

    Döndürür: (atım,) atım zamanları, saniye, artan sırada.
    """
    raise NotImplementedError("analysis.bpm.detect_beats")


def bpm_from_beats(beat_times: np.ndarray) -> float:
    """Atım zamanlarından BPM: 60 / (atımlar arası sürelerin ortancası).

    Ortanca (median) kullanılır; tek bir duraksama sonucu fazla etkilemesin diye.
    FFT'den bağımsız ikinci bir ölçüm: ikisi uyuşursa sonuca güven artar.
    """
    raise NotImplementedError("analysis.bpm.bpm_from_beats")
