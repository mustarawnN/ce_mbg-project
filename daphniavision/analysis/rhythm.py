# Ritim düzeni metrikleri.
# Atımlar arası süreler, ortalama, standart sapma, değişkenlik katsayısı (CV), RMSSD
# ve duraksama/atlanan atım sayısını hesaplar.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np

from daphniavision import config
from daphniavision.schemas import RhythmMetrics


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
    """
    raise NotImplementedError("analysis.rhythm.rhythm_metrics")
