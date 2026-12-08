# Sonucun güvenilirlik skoru (0-1).
# Spektral tepe keskinliği, sinyal/gürültü oranı ve video kalite bayraklarını birleştirir.
# Düşük skorlu sonuçlar sitede 'elle kontrol edin' uyarısıyla gösterilir.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np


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
    """
    raise NotImplementedError("analysis.quality_score.quality_score")
