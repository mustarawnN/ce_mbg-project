# Kalp modülü: kalbin bulunması ve kalp sinyalinin çıkarılması.
# Hattın giriş noktası analyze()'dır: Ali'nin pipeline.py'si kalp videoları için bunu çağırır
# (sözleşme: analyze(video, meta, overrides, progress) -> LineOutput).
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np

from daphniavision.analysis.bpm import power_spectrum
from daphniavision.analysis.filtering import clean_signal
from daphniavision.analysis.heart_analysis import analyze_heart_signal
from daphniavision.heart.signal_extract import RoiNotFoundError, extract_heart_signal
from daphniavision.schemas import (
    AnalysisType,
    AnalysisWarning,
    ExperimentMeta,
    LineOutput,
    Overrides,
    PreprocessedVideo,
    ProgressCallback,
    Severity,
)


def analyze(
    video: PreprocessedVideo,
    meta: ExperimentMeta,
    overrides: Overrides | None = None,
    progress: ProgressCallback | None = None,
) -> LineOutput:
    """Kalp hattının giriş noktası: ön işlenmiş video -> LineOutput.

    Adımlar:
      1. Kalp bölgesi: overrides.roi_mask verilmişse o (kullanıcı çizdi), yoksa ısı haritasından otomatik.
      2. Sinyal çıkarma (heart.signal_extract.extract_heart_signal).
         Yöntem overrides.extra["heart_method"] ile seçilebilir: "auto" (varsayılan),
         "mean_intensity" veya "optical_flow".
      3. Sinyal analizi (analysis.heart_analysis.analyze_heart_signal) -> HeartMetrics.
      4. LineOutput: heart = metrikler, warnings = kalp hattının uyarıları,
         artifacts = sonuç sayfası ve rapor için diziler:
           signal, timestamps, signal_clean, beat_times, spectrum_freqs, spectrum_power,
           roi_mask, heatmap (otomatik ROI'de), reference_frame (ROI'yi üstüne çizmek için ortalama kare).

    Kalp otomatik bulunamazsa hata FIRLATILMAZ: heart=None, "roi_not_found" (hata düzeyinde) uyarısı
    ve kullanıcının kalbi üstüne çizebileceği reference_frame (+ varsa heatmap) döner. Site bu durumda
    elle çizim ister ve overrides.roi_mask ile yeniden analiz başlatır.

    progress(oran 0-1, aşama adı) adım adım çağrılır; son çağrı 1.0'dır.
    Hatalar: meta.analysis_type kalp değilse, yöntem bilinmiyorsa veya ROI maskesi kare boyutunda
    değilse ValueError.
    """
    if meta.analysis_type is not AnalysisType.HEART:
        raise ValueError(f"heart.analyze yalnız kalp videoları içindir; gelen tür: {meta.analysis_type.value}")
    overrides = overrides or Overrides()
    method = overrides.extra.get("heart_method", "auto")
    report = progress or (lambda fraction, stage: None)

    # Kullanıcıya her durumda gösterilebilecek arka plan: ROI'nin üstüne çizileceği ortalama kare.
    shown = video.frames_enhanced if video.frames_enhanced is not None else video.frames
    artifacts: dict[str, np.ndarray] = {
        "reference_frame": shown.mean(axis=0).round().astype(np.uint8),
    }

    # 1-2. Kalp bölgesi + sinyal (ilerlemenin %0-80'i; en uzun kısım optik akış).
    report(0.0, "kalp_bolgesi_araniyor")
    try:
        signal = extract_heart_signal(
            video,
            roi_mask=overrides.roi_mask,
            method=method,
            progress=lambda f: report(0.8 * f, "kalp_sinyali_cikariliyor"),
        )
    except RoiNotFoundError as exc:
        if exc.heatmap is not None:
            artifacts["heatmap"] = exc.heatmap
        report(1.0, "kalp_bulunamadi")
        return LineOutput(
            heart=None,
            warnings=[AnalysisWarning("roi_not_found", str(exc), Severity.ERROR)],
            artifacts=artifacts,
        )

    # 3. Sinyal analizi: BPM, atımlar, ritim, güvenilirlik.
    report(0.8, "bpm_hesaplaniyor")
    metrics = analyze_heart_signal(signal)

    # 4. Sonuç sayfası ve rapor için diziler.
    report(0.95, "sonuc_hazirlaniyor")
    clean = clean_signal(signal.signal, signal.timestamps, signal.fps)
    freqs, power = power_spectrum(clean, signal.fps)
    artifacts.update(
        signal=signal.signal,
        timestamps=signal.timestamps,
        signal_clean=clean,
        beat_times=metrics.beat_times,
        spectrum_freqs=freqs,
        spectrum_power=power,
        roi_mask=signal.roi_mask,
    )
    if signal.heatmap is not None:
        artifacts["heatmap"] = signal.heatmap

    report(1.0, "kalp_analizi_bitti")
    return LineOutput(heart=metrics, warnings=list(metrics.warnings), artifacts=artifacts)
