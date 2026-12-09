from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from daphniavision.schemas import PreprocessedVideo


def read_video(
    video_path: str | Path,
    downscale: int = 1,
    max_frames: int | None = None,
) -> PreprocessedVideo:
    """Videoyu gri tonlu NumPy dizisine ve gerçek zaman damgalarına çevirir (geçici okuyucu)."""
    if downscale < 1:
        raise ValueError("downscale en az 1 olmalı")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames pozitif olmalı")

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Video açılamadı: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0

    frames: list[np.ndarray] = []
    timestamps_ms: list[float] = []

    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if downscale > 1:
                h, w = gray.shape[:2]
                new_w = max(1, w // downscale)
                new_h = max(1, h // downscale)
                gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

            frames.append(gray)
            timestamps_ms.append(pos_msec)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Videodan hiç kare okunamadı: {path}")

    frames_arr = np.stack(frames, axis=0).astype(np.uint8)
    ts_arr = np.asarray(timestamps_ms, dtype=np.float64) / 1000.0

    # İlk kare 0.0'dan başlasın; zaman damgaları bozuk veya sabit/azalan ise fps ile üret
    if len(ts_arr) > 1:
        ts_rel = ts_arr - ts_arr[0]
        if np.all(np.diff(ts_rel) > 0):
            timestamps = ts_rel
        else:
            timestamps = np.arange(len(frames_arr), dtype=np.float64) / fps
    else:
        timestamps = np.array([0.0], dtype=np.float64)

    return PreprocessedVideo(
        frames=frames_arr,
        timestamps=timestamps,
        fps=fps,
        source_path=str(path),
        downscale=downscale,
    )