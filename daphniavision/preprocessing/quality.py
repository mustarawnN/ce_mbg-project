"""Video kalite kontrolü.

Kare başına bayraklar (kareler SİLİNMEZ, yalnızca işaretlenir; hangi kareyi kullanmayacağına hat karar verir):
  - blurry       : Laplace varyansı videonun medyanının QUALITY_BLUR_REL_THRESHOLD katının altında (odak kayması)
  - too_dark     : ortalama parlaklık QUALITY_DARK_MEAN altında
  - too_bright   : ortalama parlaklık QUALITY_BRIGHT_MEAN üstünde veya piksellerin çoğu doymuş
  - out_of_frame : sabitleme kayması çok büyük ya da kare hizalanamadı (canlı/plaka kadrajdan kaçmış olabilir)
Video geneli uyarılar: düşük FPS, kısa kayıt, VFR (normalize edildi), tahmini zaman damgaları, çok sayıda kötü kare.

Akış: frame_quality() ham karelerde çalışır -> sabitleme -> mark_out_of_frame() -> video_warnings().

Sorumlu: Ali
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from daphniavision import config
from daphniavision.schemas import AnalysisType, AnalysisWarning, QualityFlags, Severity, VideoInfo

_PROGRESS_EVERY = 100


def frame_quality(
    frames: np.ndarray,
    *,
    analysis_scale: float | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> QualityFlags:
    """Kare başına bulanıklık ve pozlama bayraklarını hesaplar (out_of_frame şimdilik hep False)."""
    import cv2

    scale = config.QUALITY_ANALYSIS_SCALE if analysis_scale is None else analysis_scale
    n, h, w = frames.shape
    size = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
    sharpness = np.empty(n, dtype=np.float32)
    brightness = np.empty(n, dtype=np.float32)
    saturated = np.empty(n, dtype=np.float32)
    for i in range(n):
        f = frames[i]
        small = cv2.resize(f, size, interpolation=cv2.INTER_AREA) if scale != 1.0 else np.asarray(f)
        sharpness[i] = float(cv2.Laplacian(small, cv2.CV_32F).var())
        brightness[i] = float(small.mean())
        saturated[i] = float((small >= config.QUALITY_SATURATED_LEVEL).mean())
        if progress is not None and (i + 1) % _PROGRESS_EVERY == 0:
            progress((i + 1) / n, "kalite_kontrolu")

    median_sharp = float(np.median(sharpness)) if n else 0.0
    blurry = sharpness < config.QUALITY_BLUR_REL_THRESHOLD * median_sharp if median_sharp > 0 else np.zeros(n, bool)
    too_dark = brightness < config.QUALITY_DARK_MEAN
    too_bright = (brightness > config.QUALITY_BRIGHT_MEAN) | (saturated > config.QUALITY_SATURATED_FRACTION)
    if progress is not None:
        progress(1.0, "kalite_kontrolu")
    return QualityFlags(
        blurry=np.asarray(blurry, dtype=bool),
        too_dark=np.asarray(too_dark, dtype=bool),
        too_bright=np.asarray(too_bright, dtype=bool),
        out_of_frame=np.zeros(n, dtype=bool),
        sharpness=sharpness,
        brightness=brightness,
    )


def mark_out_of_frame(
    flags: QualityFlags,
    motion: np.ndarray,
    failed: np.ndarray,
    frame_size: tuple[int, int],
) -> None:
    """Sabitleme sonucundan out_of_frame bayrağını doldurur (yerinde günceller).

    motion: (n, 3) dx, dy (piksel), açı; failed: (n,) hizalanamayan kareler; frame_size: (genişlik, yükseklik).
    """
    limit = config.QUALITY_MAX_SHIFT_FRACTION * min(frame_size)
    shift = np.hypot(motion[:, 0], motion[:, 1])
    flags.out_of_frame = np.asarray(failed, dtype=bool) | (shift > limit)


def video_warnings(
    info: VideoInfo,
    analysis_type: AnalysisType,
    flags: QualityFlags,
    *,
    normalized: bool = False,
    timestamp_source: str = "ffprobe",
    duration_s: float | None = None,
) -> list[AnalysisWarning]:
    """Video geneli uyarıları üretir (analizi durdurmaz)."""
    t = analysis_type.value
    warnings: list[AnalysisWarning] = []
    min_fps, rec_fps = config.MIN_FPS[t], config.RECOMMENDED_FPS[t]
    # Kıl payı farklar (29,97 gibi) sınırın altı sayılmaz: bkz. config.FPS_TOLERANCE.
    if info.fps < min_fps * (1 - config.FPS_TOLERANCE):
        warnings.append(AnalysisWarning(
            "low_fps", f"Kare hızı düşük ({info.fps:.2f} FPS); en az {min_fps:g} FPS olmalı (önerilen {rec_fps:g}).",
        ))
    elif info.fps < rec_fps * 0.97:
        warnings.append(AnalysisWarning(
            "below_recommended_fps", f"Kare hızı {info.fps:.1f} FPS; önerilen {rec_fps:g} FPS.", Severity.INFO,
        ))

    duration = info.duration_s if duration_s is None else duration_s
    if duration < config.MIN_DURATION_S[t]:
        warnings.append(AnalysisWarning(
            "short_recording",
            f"Kayıt kısa ({duration:.1f} s); en az {config.MIN_DURATION_S[t]:g} s "
            f"(standart {config.EXPECTED_DURATION_S[t]:g} s) olmalı.",
        ))

    if normalized:
        warnings.append(AnalysisWarning(
            "vfr_normalized",
            "Video değişken kare hızlı (veya uyumsuz codec) olduğu için FFmpeg ile sabit FPS'e çevrilerek analiz edildi.",
            Severity.INFO,
        ))
    if timestamp_source != "ffprobe":
        warnings.append(AnalysisWarning(
            "timestamps_estimated",
            "Kare zamanları ffprobe ile okunamadı (FFmpeg kurulu değil olabilir); zamanlar "
            + ("OpenCV'den" if timestamp_source == "opencv" else "FPS'ten") + " tahmin edildi.",
        ))

    n = len(flags.blurry)
    if n:
        bad_ratio = float(flags.bad_frames.mean())
        if bad_ratio > config.QUALITY_BAD_FRAME_WARN_RATIO:
            parts = _flag_breakdown(flags)
            warnings.append(AnalysisWarning(
                "many_bad_frames",
                f"Karelerin %{bad_ratio * 100:.0f}'i sorunlu ({parts}). Sonucu elle kontrol edin.",
            ))
        elif flags.out_of_frame.any():
            warnings.append(AnalysisWarning(
                "frames_out_of_frame",
                f"{int(flags.out_of_frame.sum())} karede büyük kayma veya hizalama hatası var.",
                Severity.INFO,
            ))
    return warnings


def _flag_breakdown(flags: QualityFlags) -> str:
    names: dict[str, Any] = {
        "bulanık": flags.blurry, "karanlık": flags.too_dark,
        "parlak": flags.too_bright, "kadraj dışı": flags.out_of_frame,
    }
    return ", ".join(f"{k}: {int(v.sum())}" for k, v in names.items() if v.any()) or "—"
