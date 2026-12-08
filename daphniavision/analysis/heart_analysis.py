# Sinyal tarafının giriş noktası.
# HeartSignal'ı (görüntü tarafının çıktısı) alır, filtreleme -> BPM -> atımlar -> ritim -> güvenilirlik
# adımlarını sırayla çalıştırır ve HeartMetrics döndürür.
# pipeline.py, site ve testler sinyal tarafını bu tek fonksiyon üzerinden kullanır; içerideki
# adımlar değişse de dışarıdan bakan kod etkilenmez.

from __future__ import annotations

from daphniavision.schemas import HeartMetrics, HeartSignal


def analyze_heart_signal(signal: HeartSignal) -> HeartMetrics:
    """HeartSignal -> HeartMetrics.

    Adımlar:
      1. filtering.clean_signal          (detrend + band geçiren filtre)
      2. bpm.estimate_bpm_fft            (ana BPM)
      3. bpm.detect_beats                (atım zamanları) + bpm.bpm_from_beats (ikinci BPM)
      4. rhythm.rhythm_metrics           (ritim; < 3 atımda None)
      5. quality_score.quality_score     (0-1)
      6. Uyarılar: düşük güvenilirlik, iki BPM'in uyuşmaması, kısa kayıt (config.HEART_MIN_RECORD_SECONDS)
    signal.valid verilmişse geçersiz kareler kalite skoruna yansıtılır.
    """
    raise NotImplementedError("analysis.heart_analysis.analyze_heart_signal")
