# Testlerin diskteki bir videoyu PreprocessedVideo olarak okuması için küçük yardımcı.
# Kalp hattı yazılırken Ali'nin ön işlemesi hazır olmadığı için geçici bir okuyucu
# (daphniavision/heart/video_reader.py) kullanılıyordu; ön işleme gelince o dosya silindi.
# Buradaki read_video, Ali'nin preprocessing.read_frames fonksiyonunu çağırır: testler videoyu
# gerçek okuyucuyla okur, ama tam ön işlemenin (normalizasyon, sabitleme, kalite) süresini beklemez.
# Sorumlu: Vahit

from __future__ import annotations

from pathlib import Path

import numpy as np

from daphniavision.preprocessing import probe, read_frames
from daphniavision.schemas import PreprocessedVideo


def read_video(path: str | Path, downscale: int = 1, max_frames: int | None = None) -> PreprocessedVideo:
    """Videoyu gri tonlu kareler ve gerçek zaman damgalarıyla PreprocessedVideo olarak okur.

    downscale: kareler bu kat küçültülür (referans videolar 1280x1024; küçültmeden 2000 kare ~2,6 GB).
    max_frames: en fazla bu kadar kare okunur (None = hepsi).
    quality None bırakılır: kalite bayrakları tam ön işlemede hesaplanır.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {path}")
    info = probe(path)
    frames, timestamps = read_frames(path, scale=1.0 / downscale, max_frames=max_frames)
    if len(frames) == 0:
        raise ValueError(f"Videodan hiç kare okunamadı: {path}")
    fps = float(info.fps)
    if fps <= 0:
        gaps = np.diff(np.asarray(timestamps, dtype=float))
        fps = float(1.0 / np.median(gaps)) if len(gaps) and np.median(gaps) > 0 else 30.0
    return PreprocessedVideo(
        frames=frames,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        fps=fps,
        original_size=(int(info.width), int(info.height)),
        source_path=str(path),
        scale=1.0 / downscale,
        is_vfr=bool(getattr(info, "is_vfr", False)),
        info=info,
    )
