# BPM ve atım tespiti.
# Güç spektrumunu (FFT/Welch) hesaplar, en güçlü tepeden dakikadaki atım sayısını (BPM) bulur.
# find_peaks ile her atımın zamanını ve toplam atım sayısını çıkarır.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from daphniavision import config
from daphniavision.analysis.filtering import bandpass, detrend

# Harmonik tuzağı: bulunan tepenin YARI frekansında, gücü bulunan tepenin en az bu oranı kadar
# bir tepe varsa, asıl (temel) frekans odur. Harmonik genliği temelin 1,5 katı olsa bile
# temelin gücü harmoniğin 1 / 1,5² ≈ 0,44'ü kadardır; saf gürültü tepeleri ise çok daha zayıf kalır.
HARMONIC_POWER_RATIO = 0.2

# Atım tespiti: iki tepe, beklenen atım aralığının bu oranından daha yakın olamaz.
# 0,5 değil 0,6: ritim düzensizliğine (%10-20) yer bırakırken çift tepe sayma riskini azaltır.
MIN_BEAT_DISTANCE_FRACTION = 0.6
# Tepe, sinyalin standart sapmasının bu katı kadar çevresinden yükselmeli (gürültü tepecikleri elensin).
MIN_PROMINENCE_STD = 0.3
# Tepe yüksekliği, tepe yüksekliklerinin ortancasının bu oranından düşükse atım sayılmaz.
MIN_HEIGHT_FRACTION = 0.5


def power_spectrum(values: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Sinyalin güç spektrumu (pencereli FFT).

    Döndürür: (frekanslar_hz, güç). İki dizi aynı uzunlukta; sonuç sayfasında grafik olarak da çizilir.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x - x.mean()
    # Hann penceresi: sinyalin başı ve sonu birbirine uymadığında FFT bu "kopukluğu" bütün
    # frekanslara yayar (spektral sızıntı). Pencere kenarları yumuşatıp sızıntıyı azaltır;
    # güçlü vücut kaymasının (0,2 Hz) kalp bandına taşmasını da engeller.
    spectrum = np.fft.rfft(x * np.hanning(len(x)))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fps)
    return freqs, np.abs(spectrum) ** 2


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
    values = np.asarray(values, dtype=np.float64)
    t = np.arange(len(values)) / fps
    clean = bandpass(detrend(values, t), fps, band_hz)
    freqs, power = power_spectrum(clean, fps)

    in_band = np.flatnonzero((freqs >= band_hz[0]) & (freqs <= band_hz[1]))
    peak = in_band[np.argmax(power[in_band])]

    # Harmonik tuzağı: yarı frekansın çevresinde (± 2 kutu) yeterince güçlü bir tepe var mı?
    half = int(round(peak / 2))
    if freqs[half] >= band_hz[0]:
        lo, hi = max(half - 2, 0), half + 3
        candidate = lo + int(np.argmax(power[lo:hi]))
        if power[candidate] >= HARMONIC_POWER_RATIO * power[peak]:
            peak = candidate

    return float(_interpolate_peak(freqs, power, peak) * 60.0)


def _interpolate_peak(freqs: np.ndarray, power: np.ndarray, i: int) -> float:
    """Tepenin gerçek frekansını iki komşusuyla tahmin eder (parabolik ara değerleme).

    FFT frekansları kutular hâlindedir (20 sn'de 0,05 Hz = 3 BPM aralıkla). Gerçek frekans iki kutu
    arasındaysa güç iki komşuya paylaşılır. Tepe ve komşularının LOGARİTMİK gücüne bir parabol
    oturtulup parabolün tepesi alınır: Hann penceresiyle tepe şekli Gauss'a yakın olduğu için
    log-güç neredeyse tam bir paraboldür ve hata kutu aralığının çok altına iner.
    """
    if i <= 0 or i >= len(power) - 1:
        return float(freqs[i])
    a, b, c = np.log(power[i - 1 : i + 2] + 1e-30)
    denominator = a - 2 * b + c
    if denominator >= 0:          # tepe değil (düz veya çukur): ara değerleme yapılamaz
        return float(freqs[i])
    offset = 0.5 * (a - c) / denominator          # -0,5 .. +0,5 kutu
    return float(freqs[i] + offset * (freqs[1] - freqs[0]))


def detect_beats(values: np.ndarray, timestamps: np.ndarray, bpm: float) -> np.ndarray:
    """Temizlenmiş sinyaldeki tepelerden her atımın zamanını bulur (scipy.signal.find_peaks).

    `bpm` (FFT sonucu) tepeler arası asgari mesafeyi belirlemek için kullanılır: iki atım
    beklenen aralığın ~%60'ından daha yakın olamaz (MIN_BEAT_DISTANCE_FRACTION). Böylece gürültü tepecikleri atım sayılmaz.

    İpucu (testlerin deneme koduyla doğrulanması sırasında öğrenildi): Atlanan atımın yanında
    gürültü küçük bir tepe oluşturabilir. Yalnızca mesafe şartı bunu elemiyor; tepenin YÜKSEKLİĞİ
    tipik atım tepesinin (ör. tepe yüksekliklerinin ortancasının) yarısından azsa atım sayılmamalı.

    Döndürür: (atım,) atım zamanları, saniye, artan sırada.
    """
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if bpm <= 0:
        raise ValueError("bpm pozitif olmalı")
    if len(values) < 3:
        return np.empty(0)

    # Kare cinsinden mesafe için kare süresi: gerçek zaman damgalarından (ortanca aralık).
    frame_dt = float(np.median(np.diff(timestamps)))
    expected_ibi_frames = (60.0 / bpm) / frame_dt
    distance = max(1, int(MIN_BEAT_DISTANCE_FRACTION * expected_ibi_frames))

    peaks, _ = find_peaks(values, distance=distance, prominence=MIN_PROMINENCE_STD * np.std(values))
    if len(peaks) == 0:
        return np.empty(0)

    # Alçak tepeler atım değil (ör. atlanan atımın yanındaki gürültü tepeciği).
    heights = values[peaks]
    peaks = peaks[heights >= MIN_HEIGHT_FRACTION * np.median(heights)]
    return _subframe_times(values, timestamps, peaks)


def _subframe_times(values: np.ndarray, timestamps: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Tepe zamanlarını kare arasına inceltir (tepe ve iki komşusuna parabol).

    Neden: Tepe zamanı kareye yuvarlanırsa hızlı kalpte aralıklar tam kare sayısına takılır.
    Ör. 420 BPM = 7 Hz, 30 FPS'te bir atım ~4,3 kare; aralıklar 4 veya 5 kare (450 / 360 BPM)
    çıkar ve tepe sayımından BPM hep yanlış olur. Parabolün tepesi kesirli kareyi verir.
    """
    times = timestamps[peaks].astype(np.float64)
    inner = (peaks > 0) & (peaks < len(values) - 1)
    i = peaks[inner]
    a, b, c = values[i - 1], values[i], values[i + 1]
    denominator = a - 2 * b + c
    safe = denominator < 0                                  # gerçekten tepe (aşağı bakan parabol)
    offset = np.zeros(len(i))
    offset[safe] = 0.5 * (a[safe] - c[safe]) / denominator[safe]      # -0,5 .. +0,5 kare
    # Kesirli kare -> zaman: komşu zaman damgaları arasında doğrusal ara değer (değişken FPS'e uygun).
    left = np.where(offset < 0, timestamps[i - 1], timestamps[i])
    right = np.where(offset < 0, timestamps[i], timestamps[i + 1])
    frac = np.where(offset < 0, 1 + offset, offset)
    times[inner] = left + frac * (right - left)
    return times


def bpm_from_beats(beat_times: np.ndarray) -> float:
    """Atım zamanlarından BPM: 60 / (atımlar arası sürelerin ortancası).

    Ortanca (median) kullanılır; tek bir duraksama sonucu fazla etkilemesin diye.
    FFT'den bağımsız ikinci bir ölçüm: ikisi uyuşursa sonuca güven artar.

    Hata: 2'den az atım varsa (aralık yok) ValueError.
    """
    beat_times = np.asarray(beat_times, dtype=np.float64)
    if len(beat_times) < 2:
        raise ValueError("BPM için en az 2 atım gerekli")
    return float(60.0 / np.median(np.diff(beat_times)))
