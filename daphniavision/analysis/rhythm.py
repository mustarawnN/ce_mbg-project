# Ritim düzeni metrikleri.
# Atımlar arası süreler, ortalama, standart sapma, değişkenlik katsayısı (CV), RMSSD
# ve duraksama/atlanan atım sayısını hesaplar.
#
# Uzun bir atım aralığının iki sebebi olabilir: kalp gerçekten atlamıştır (duraksama) ya da
# program o atımı bulamamıştır (tespit hatası). İkisi atım zamanlarına bakarak ayırt edilemez;
# sinyale bakılır: tespit hatasında o anda sinyalde tepe DURUYORDUR, gerçek duraksamada yoktur.
# Ayrım önemli: tespit hatası sayılmazsa düzenli bir kalp çok düzensiz görünür (gerçek bir
# videoda ritim düzensizliği %41,6 çıkmıştı, oysa kalp düzenliydi).
# Sorumlu: Mustafa (kaçırılan atım ayrımını Vahit ekledi)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from daphniavision import config


@dataclass
class RhythmMetrics:
    """Atımlar arası sürelerden (IBI: inter-beat interval) hesaplanan ritim düzeni.

    Kalp hattının iç yapısıdır; sonuç HeartMetrics'in ibi_* ve pause_count alanlarına aktarılır.
    """

    mean_ibi_s: float             # ortalama atım aralığı (s)
    sd_ibi_s: float               # standart sapma (s)
    cv: float                     # değişkenlik katsayısı = sd / ortalama (birimsiz)
    rmssd_s: float                # ardışık farkların karelerinin ortalamasının karekökü (s)
    pause_count: int              # kalbin gerçekten atlaması (config.RHYTHM_PAUSE_FACTOR)
    missed_beat_count: int = 0    # programın bulamadığı, sinyalde tepesi duran atım sayısı


def rhythm_metrics(
    beat_times: np.ndarray,
    pause_factor: float = config.RHYTHM_PAUSE_FACTOR,
    signal: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
) -> RhythmMetrics | None:
    """Atım zamanlarından ritim düzeni.

    IBI (inter-beat interval) = ardışık atımlar arası süreler.
    - mean_ibi_s, sd_ibi_s: ortalama ve standart sapma
    - cv = sd / ortalama
    - rmssd_s = sqrt(ortalama(ardışık IBI farklarının karesi))
    - pause_count: uzun olup kaçırılan atımla açıklanamayan aralıklar (kalp gerçekten atlamış)
    - missed_beat_count: sinyalde tepesi olduğu hâlde atım listesine girmemiş atım sayısı

    signal ve timestamps verilirse uzun aralıkların içine bakılır. Orada belirgin bir tepe varsa
    atım kaçırılmıştır: aralık o tepenin GERÇEK zamanından bölünüp ritim ölçülerine öyle katılır.
    Sinyal verilmezse bu ayrım yapılmaz ve eski davranış korunur.

    En az 3 atım (2 aralık) yoksa ritim hesaplanamaz: None döndürür.

    Not: GERÇEK duraksama aralıkları ortalama, SD, CV ve RMSSD'ye DAHİLDİR. Ritmi bozan şey tam da
    duraksamalardır; çıkarılsalar düzensiz bir kalp düzenli görünürdü.
    """
    beat_times = np.asarray(beat_times, dtype=np.float64)
    if len(beat_times) < 3:
        return None

    ibi = np.diff(beat_times)                       # atımlar arası süreler (s)
    median_ibi = float(np.median(ibi))
    long = ibi > pause_factor * median_ibi

    missed = 0
    pause_count = 0
    corrected: list[float] = []                     # ritim ölçülerinde kullanılacak aralıklar
    for index, interval in enumerate(ibi):
        if not long[index]:
            corrected.append(float(interval))
            continue
        pieces = _split_at_hidden_beats(signal, timestamps, beat_times[index],
                                        beat_times[index + 1], median_ibi)
        if pieces is None:
            corrected.append(float(interval))       # gerçek duraksama: olduğu gibi kalır
            pause_count += 1
        else:
            corrected.extend(pieces)
            missed += len(pieces) - 1
    ibi_for_stats = np.asarray(corrected, dtype=np.float64)

    mean_ibi = float(ibi_for_stats.mean())
    # Popülasyon standart sapması (ddof=0): elimizdeki aralıkların kendisini özetliyoruz,
    # bir örneklemden büyük bir topluluğu tahmin etmiyoruz.
    sd_ibi = float(ibi_for_stats.std())
    # RMSSD: ARDIŞIK aralıkların ne kadar zıpladığı. SD yavaş değişimi de (ör. kalbin giderek
    # yavaşlaması) ölçer; RMSSD ise yalnız atımdan atıma düzensizliği.
    rmssd = float(np.sqrt(np.mean(np.diff(ibi_for_stats) ** 2))) if len(ibi_for_stats) > 1 else 0.0

    return RhythmMetrics(
        mean_ibi_s=mean_ibi,
        sd_ibi_s=sd_ibi,
        cv=sd_ibi / mean_ibi if mean_ibi else 0.0,
        rmssd_s=rmssd,
        pause_count=pause_count,
        missed_beat_count=missed,
    )


def _split_at_hidden_beats(
    signal: np.ndarray | None,
    timestamps: np.ndarray | None,
    start_s: float,
    end_s: float,
    median_ibi: float,
) -> list[float] | None:
    """Uzun bir aralığı, içinde kalan sinyal tepelerinden böler.

    Dönen liste, kaçırılan atımlar sayılınca ortaya çıkan aralıklardır. Bölünemiyorsa (sinyal yok,
    tepe yok ya da bölünce ortaya mantıksız aralıklar çıkıyorsa) None döner: o zaman aralık gerçek
    bir duraksamadır.

    Tepenin ZAMANI kullanılır, aralık eşit parçalara bölünmez: atımın nerede olduğunu biliyorsak
    ritmi olduğu gibi ölçeriz.
    """
    if signal is None or timestamps is None:
        return None
    signal = np.asarray(signal, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)

    margin = config.RHYTHM_MISSED_MARGIN * median_ibi      # kenarlardaki atımların eteğine takılma
    inside = (timestamps > start_s + margin) & (timestamps < end_s - margin)
    if inside.sum() < 3:
        return None
    amplitude = float(np.percentile(signal, 90) - np.percentile(signal, 10))
    if amplitude <= 0:
        return None

    peaks, _ = find_peaks(signal[inside], prominence=config.RHYTHM_MISSED_PEAK_FRACTION * amplitude)
    if not len(peaks) or len(peaks) > config.RHYTHM_MAX_MISSED_BEATS:
        return None

    times = [start_s, *timestamps[inside][peaks].tolist(), end_s]
    pieces = [float(b - a) for a, b in zip(times, times[1:])]
    # Bölme ancak ortaya çıkan aralıkların hepsi makul bir atım aralığıysa kabul edilir.
    if any(p < config.RHYTHM_MISSED_MIN_RATIO * median_ibi
           or p > config.RHYTHM_PAUSE_FACTOR * median_ibi for p in pieces):
        return None
    return pieces
