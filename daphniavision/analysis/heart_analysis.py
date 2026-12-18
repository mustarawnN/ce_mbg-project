# Sinyal tarafının giriş noktası.
# HeartSignal'ı (görüntü tarafının çıktısı) alır, filtreleme -> BPM -> atımlar -> ritim -> güvenilirlik
# adımlarını sırayla çalıştırır ve HeartMetrics döndürür.
# pipeline.py, site ve testler sinyal tarafını bu tek fonksiyon üzerinden kullanır; içerideki
# adımlar değişse de dışarıdan bakan kod etkilenmez.

from __future__ import annotations

import math

from daphniavision import config
from daphniavision.analysis.bpm import bpm_from_beats, detect_beats, estimate_bpm_fft
from daphniavision.analysis.filtering import clean_signal
from daphniavision.analysis.quality_score import quality_score
from daphniavision.analysis.rhythm import rhythm_metrics
from daphniavision.schemas import AnalysisWarning, HeartMetrics, HeartSignal, Severity

# İki BPM yöntemi bundan fazla ayrışırsa kullanıcı uyarılır (yarı / iki kat frekans hatası işareti olabilir).
DISAGREEMENT_WARN_FRACTION = 0.1


def analyze_heart_signal(signal: HeartSignal) -> HeartMetrics:
    """HeartSignal -> HeartMetrics.

    Adımlar:
      1. filtering.clean_signal          (detrend + band geçiren filtre)
      2. bpm.estimate_bpm_fft            (ana BPM)
      3. bpm.detect_beats                (atım zamanları) + bpm.bpm_from_beats (ikinci BPM)
      4. rhythm.rhythm_metrics           (ritim; < 3 atımda ibi_* alanları None kalır)
      5. quality_score.quality_score     (0-1, HeartMetrics.reliability)
      6. Uyarılar: düşük güvenilirlik, iki BPM'in uyuşmaması, kaçırılan atım,
         kısa kayıt (config.HEART_MIN_RECORD_SECONDS)
    signal.valid verilmişse geçersiz kareler kalite skoruna yansıtılır.

    2'den az atım bulunursa tepe sayımından BPM hesaplanamaz: bpm_peaks = NaN olur ve
    güvenilirlik skoru 0'a iner (sitede "elle kontrol edin").
    """
    clean = clean_signal(signal.signal, signal.timestamps, signal.fps)

    # FFT'ye HAM sinyal verilir; estimate_bpm_fft temizliği kendisi (kendi bandıyla) yapar.
    bpm_fft = estimate_bpm_fft(signal.signal, signal.fps)

    beat_times = detect_beats(clean, signal.timestamps, bpm_fft)
    bpm_peaks = bpm_from_beats(beat_times) if len(beat_times) >= 2 else math.nan

    # Sinyal de verilir: uzun aralıkların gerçek duraksama mı, kaçırılan atım mı olduğu ayrılsın.
    rhythm = rhythm_metrics(beat_times, signal=clean, timestamps=signal.timestamps)
    score = quality_score(clean, signal.fps, bpm_fft, bpm_peaks, frame_ok=signal.valid)

    metrics = HeartMetrics(
        bpm=bpm_fft,                       # sitede ve veritabanında gösterilen BPM
        beat_count=len(beat_times),
        ibi_mean_s=rhythm.mean_ibi_s if rhythm else None,
        ibi_sd_s=rhythm.sd_ibi_s if rhythm else None,
        ibi_cv=rhythm.cv if rhythm else None,
        rmssd_s=rhythm.rmssd_s if rhythm else None,
        pause_count=rhythm.pause_count if rhythm else None,
        missed_beat_count=rhythm.missed_beat_count if rhythm else 0,
        reliability=score,
        method=signal.method,
        bpm_fft=bpm_fft,
        bpm_peaks=bpm_peaks,
        beat_times=beat_times,
        duration_s=signal.duration_s,
    )
    metrics.warnings = _warnings(signal, metrics)
    return metrics


def _warnings(signal: HeartSignal, m: HeartMetrics) -> list[AnalysisWarning]:
    """Sitede ve raporda gösterilecek, kullanıcının anlayacağı dilde uyarılar."""
    warnings: list[AnalysisWarning] = []
    if m.needs_manual_check:
        warnings.append(AnalysisWarning(
            "low_reliability",
            f"Güvenilirlik düşük ({m.reliability:.2f}). Sonucu videoyu izleyerek elle kontrol edin.",
        ))
    if math.isnan(m.bpm_peaks):
        warnings.append(AnalysisWarning(
            "no_beats", "Atımlar ayrı ayrı bulunamadı; yalnız frekans analizi sonucu var.",
        ))
    elif m.bpm_disagreement > DISAGREEMENT_WARN_FRACTION * m.bpm_fft:
        warnings.append(AnalysisWarning(
            "bpm_disagreement",
            f"İki yöntem uyuşmuyor: frekans analizi {m.bpm_fft:.0f} BPM, atım sayımı {m.bpm_peaks:.0f} BPM.",
        ))
    if m.missed_beat_count:
        warnings.append(AnalysisWarning(
            "missed_beats",
            f"{m.missed_beat_count} atım sinyalde göründüğü hâlde sayılamadı; ritim ölçüleri bu "
            "atımlar tamamlanarak hesaplandı. Atım sayısı gerçekte biraz daha yüksektir.",
            Severity.INFO,
        ))
    if m.ibi_mean_s is None:
        warnings.append(AnalysisWarning("no_rhythm", "Ritim hesaplanamadı (3'ten az atım)."))
    if m.duration_s < config.HEART_MIN_RECORD_SECONDS:
        warnings.append(AnalysisWarning(
            "short_recording",
            f"Kayıt kısa ({m.duration_s:.0f} sn); en az {config.HEART_MIN_RECORD_SECONDS} sn önerilir.",
        ))
    if signal.fps < config.HEART_MIN_FPS * (1 - config.FPS_TOLERANCE):
        warnings.append(AnalysisWarning(
            "low_fps",
            f"Kare hızı düşük ({signal.fps:.2f} FPS); en az {config.HEART_MIN_FPS} FPS önerilir.",
        ))
    if signal.valid is not None and len(signal.valid) and not signal.valid.all():
        bad = 100.0 * (1 - signal.valid.mean())
        warnings.append(AnalysisWarning(
            "bad_frames", f"Bozuk kare oranı: %{bad:.0f} (bulanık, karanlık veya kadraj dışı).",
        ))
    return warnings
