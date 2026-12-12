# Ritim düzeni metrikleri.
# Atımlar arası süreler, ortalama, standart sapma, değişkenlik katsayısı (CV), RMSSD
# ve duraksama/atlanan atım sayısını hesaplar.
# Sorumlu: Mustafa

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
    pause_count: int              # duraksama / atlanan atım sayısı (config.RHYTHM_PAUSE_FACTOR)


def rhythm_metrics(
    beat_times: np.ndarray,
    pause_factor: float = config.RHYTHM_PAUSE_FACTOR,
) -> RhythmMetrics | None:
    """Atım zamanlarından ritim düzeni.

    IBI (inter-beat interval) = ardışık atımlar arası süreler.
    - mean_ibi_s, sd_ibi_s: ortalama ve standart sapma
    - cv = sd / ortalama
    - rmssd_s = sqrt(ortalama(ardışık IBI farklarının karesi))
    - pause_count: IBI > pause_factor x ORTANCA(IBI) olan aralık sayısı.
      Ortanca kullanılır çünkü duraksamalar ortalamayı büyütüp kendi tespitlerini zorlaştırır.

    En az 3 atım (2 aralık) yoksa ritim hesaplanamaz: None döndürür.

    Not: Duraksama aralıkları ortalama, SD, CV ve RMSSD'ye DAHİLDİR. Ritmi bozan şey tam da
    duraksamalardır; çıkarılsalar düzensiz bir kalp düzenli görünürdü.
    """
    beat_times = np.asarray(beat_times, dtype=np.float64)
    if len(beat_times) < 3:
        return None

    ibi = np.diff(beat_times)                       # atımlar arası süreler (s)
    mean_ibi = float(ibi.mean())
    # Popülasyon standart sapması (ddof=0): elimizdeki aralıkların kendisini özetliyoruz,
    # bir örneklemden büyük bir topluluğu tahmin etmiyoruz.
    sd_ibi = float(ibi.std())
    # RMSSD: ARDIŞIK aralıkların ne kadar zıpladığı. SD yavaş değişimi de (ör. kalbin giderek
    # yavaşlaması) ölçer; RMSSD ise yalnız atımdan atıma düzensizliği.
    rmssd = float(np.sqrt(np.mean(np.diff(ibi) ** 2)))
    pause_count = int(np.sum(ibi > pause_factor * np.median(ibi)))

    return RhythmMetrics(
        mean_ibi_s=mean_ibi,
        sd_ibi_s=sd_ibi,
        cv=sd_ibi / mean_ibi,
        rmssd_s=rmssd,
        pause_count=pause_count,
    )
