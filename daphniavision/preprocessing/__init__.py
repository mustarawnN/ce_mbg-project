"""Ön işleme modülü: videonun analize hazırlanması.

Pipeline'ın çağırdığı giriş fonksiyonu:
    preprocess(video_path, meta, progress=None, *, work_dir=None) -> PreprocessedVideo

Adımlar (ilerleme oranları):
  1. Video bilgisi (ffprobe)                                  %0-3
  2. Gerekiyorsa FFmpeg ile sabit FPS'e çevirme (VFR/codec)   %3-8
  3. Kareleri 0,5 ölçekte, gri, diskte np.memmap olarak okuma  %8-45
  4. Kare başına kalite bayrakları (ham karelerde)            %45-55
  5. Global sabitleme (yerinde)                               %55-85
  6. Yalnızca kalpte: CLAHE'li ayrı kopya (frames_enhanced)   %85-100

Kareler salt okunur np.memmap olarak teslim edilir. Run bitince release(video) geçici dosyaları siler.

Sorumlu: Ali
"""

from __future__ import annotations

import gc
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np

from daphniavision import config
from daphniavision.preprocessing import enhance, quality, stabilize, video_io
from daphniavision.preprocessing.video_io import (
    VideoReadError,
    ffmpeg_available,
    iter_frames,
    normalize,
    probe,
    read_frames,
    read_video,
)
from daphniavision.schemas import AnalysisType, AnalysisWarning, ExperimentMeta, PreprocessedVideo

__all__ = [
    "VideoReadError", "cleanup_stale_work", "ffmpeg_available", "iter_frames", "normalize", "preprocess",
    "probe", "read_frames", "read_video", "release",
]

ProgressFn = Callable[[float, str], None]


def _span(progress: ProgressFn | None, start: float, end: float) -> ProgressFn:
    def report(fraction: float, stage: str) -> None:
        if progress is not None:
            progress(start + (end - start) * min(max(fraction, 0.0), 1.0), stage)

    return report


def _readonly(arr: np.ndarray, path: Path) -> np.ndarray:
    """Yazılabilir memmap'i diske boşaltıp aynı dosyayı salt okunur açar (hatlar yanlışlıkla değiştiremesin)."""
    shape = arr.shape
    if hasattr(arr, "flush"):
        arr.flush()
    del arr
    return np.memmap(path, dtype=np.uint8, mode="r", shape=shape)


def preprocess(
    video_path: str | Path,
    meta: ExperimentMeta,
    progress: ProgressFn | None = None,
    *,
    work_dir: str | Path | None = None,
    scale: float | None = None,
    use_memmap: bool | None = None,
    stabilize_frames: bool | None = None,
    clahe: bool | None = None,
) -> PreprocessedVideo:
    """Videoyu analize hazırlar. Ayarlar verilmezse config.py'den analiz türüne göre okunur."""
    t: AnalysisType = meta.analysis_type
    settings = config.preprocessing_settings(t)
    if scale is not None:
        settings["scale"] = scale
    if use_memmap is not None:
        settings["use_memmap"] = use_memmap
    if stabilize_frames is not None:
        settings["stabilize"] = stabilize_frames
    if clahe is not None:
        settings["clahe"] = clahe
    if t is AnalysisType.SWIMMING:
        settings["clahe"] = False  # kural: yüzmede CLAHE yok

    video_path = Path(video_path)
    work = Path(work_dir) if work_dir else config.WORK_DIR / uuid.uuid4().hex
    extra_warnings: list[AnalysisWarning] = []
    temp_files: list[str] = []
    t0 = time.perf_counter()

    try:
        # 1. Bilgi
        _span(progress, 0.0, 0.03)(0.0, "video_bilgisi")
        info = probe(video_path)

        # 2. Normalizasyon (yalnızca gerekiyorsa)
        read_path, read_info, normalized = video_path, info, False
        need, reason = video_io.needs_normalization(info)
        if need:
            if ffmpeg_available():
                _span(progress, 0.03, 0.08)(0.0, "normalizasyon")
                read_path = normalize(video_path, info)
                read_info = probe(read_path)
                normalized = True
            else:
                extra_warnings.append(AnalysisWarning(
                    "normalize_skipped",
                    f"Video sabit FPS'e çevrilmeliydi ({reason}) ama FFmpeg kurulu değil; orijinal dosya okundu.",
                ))

        # 3. Okuma
        frames_path: Path | None = None
        if settings["use_memmap"]:
            work.mkdir(parents=True, exist_ok=True)
            frames_path = work / "frames.u8"
            temp_files.append(str(frames_path))
        res = read_video(
            read_path, scale=settings["scale"], step=settings["step"], out_path=frames_path,
            frame_times=read_info.frame_times, fps=read_info.fps, expected_frames=read_info.n_frames,
            progress=_span(progress, 0.08, 0.45),
        )
        frames = res.frames
        n, h, w = frames.shape

        # 4. Kalite (ham kareler)
        flags = quality.frame_quality(frames, progress=_span(progress, 0.45, 0.55))

        # 5. Sabitleme (global, yerinde)
        motion = None
        if settings["stabilize"]:
            st = stabilize.stabilize(
                frames, method=settings["stab_method"], valid=~flags.bad_frames,
                progress=_span(progress, 0.55, 0.85),
            )
            motion = st.motion
            settings["stab_method_used"] = st.method
            quality.mark_out_of_frame(flags, st.motion, st.failed, (w, h))

        # 6. CLAHE'li ayrı kopya (yalnızca kalp)
        enhanced = None
        if settings["clahe"]:
            out = None
            enh_path: Path | None = None
            if settings["use_memmap"]:
                enh_path = work / "frames_clahe.u8"
                temp_files.append(str(enh_path))
                out = np.memmap(enh_path, dtype=np.uint8, mode="w+", shape=frames.shape)
            enhanced = enhance.apply_clahe(frames, out=out, progress=_span(progress, 0.85, 1.0))
            if enh_path is not None:
                enhanced = _readonly(enhanced, enh_path)
        if frames_path is not None:
            frames = _readonly(frames, frames_path)

        duration = float(res.timestamps[-1] + 1.0 / read_info.fps) if n else 0.0
        flags.warnings = quality.video_warnings(
            info, t, flags, normalized=normalized, timestamp_source=res.timestamp_source, duration_s=duration,
        ) + extra_warnings
        settings.update({
            "timestamp_source": res.timestamp_source,
            "normalized": normalized,
            "frame_shape": [int(n), int(h), int(w)],
            "preprocess_time_s": round(time.perf_counter() - t0, 2),
        })
        if progress is not None:
            progress(1.0, "on_isleme_tamam")

        return PreprocessedVideo(
            frames=frames,
            timestamps=res.timestamps,
            fps=float(read_info.fps),
            original_size=res.source_size,
            source_path=str(video_path),
            scale=float(settings["scale"]),
            crop=res.crop,
            is_vfr=bool(info.is_vfr),
            frames_enhanced=enhanced,
            quality=flags,
            motion=motion,
            read_path=str(read_path),
            info=info,
            settings=settings,
            temp_files=temp_files,
        )
    except Exception:
        _delete_files(temp_files)
        if not work_dir and work.exists():
            shutil.rmtree(work, ignore_errors=True)
        raise


def _delete_files(paths: list[str]) -> list[str]:
    gc.collect()  # Windows'ta açık memmap'ler kapanmadan dosya silinemez
    left: list[str] = []
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)
        except PermissionError:
            left.append(p)
    return left


def release(video: PreprocessedVideo) -> list[str]:
    """Geçici np.memmap kare dosyalarını siler; silinemeyenleri (Windows'ta hâlâ açık olanlar) döndürür.

    Çağrıdan sonra video.frames / video.frames_enhanced KULLANILMAMALIDIR.
    config.PREPROC_KEEP_WORK_FILES True ise hiçbir şey silinmez.
    """
    if config.PREPROC_KEEP_WORK_FILES or not video.temp_files:
        return []
    paths = list(video.temp_files)
    video.temp_files = []
    video.frames = np.empty((0, 0, 0), dtype=np.uint8)
    video.frames_enhanced = None
    left = _delete_files(paths)
    for p in paths:
        parent = Path(p).parent
        if parent.name == "work" or parent.parent == config.WORK_DIR:
            try:
                parent.rmdir()  # yalnızca boşsa siler
            except OSError:
                pass
    return left


def cleanup_stale_work(max_age_hours: float = 24.0) -> int:
    """Yarım kalmış/silinememiş eski geçici kare klasörlerini temizler. Silinen klasör sayısını döndürür."""
    cutoff = time.time() - max_age_hours * 3600
    candidates: list[Path] = []
    if config.WORK_DIR.exists():
        candidates += [p for p in config.WORK_DIR.iterdir() if p.is_dir()]
    if config.RUNS_DIR.exists():
        candidates += [p / "work" for p in config.RUNS_DIR.iterdir() if (p / "work").is_dir()]
    removed = 0
    for d in candidates:
        try:
            if d.stat().st_mtime < cutoff:
                shutil.rmtree(d)
                removed += 1
        except OSError:
            continue
    return removed
