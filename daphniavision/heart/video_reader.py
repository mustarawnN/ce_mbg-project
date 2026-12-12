# GEÇİCİ video okuyucu (yol haritası 4.1).
# Ali'nin preprocessing/video_io.py modülü hazır olana kadar kalp hattının gerçek videoları
# okuyabilmesi için. Videoyu gri tonlu kareler + gerçek zaman damgaları olarak PreprocessedVideo'ya çevirir.
# Ali'nin modülü gelince bu dosya silinir ve çağıran yerler video_io'ya yönlendirilir;
# çıktı aynı sözleşme (PreprocessedVideo) olduğu için kalp kodunun geri kalanı değişmez.
# Sorumlu: Mustafa

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from daphniavision.schemas import PreprocessedVideo


def read_video(path: str | Path, downscale: int = 1, max_frames: int | None = None) -> PreprocessedVideo:
    """Videoyu okuyup gri tonlu kareler ve zaman damgalarıyla PreprocessedVideo döndürür.

    Parametreler:
        path:       video dosyası (.mp4, .avi ...)
        downscale:  kareler bu kat küçültülür (cv2.resize, INTER_AREA). Referans videolar 1280x1024;
                    küçültmeden 2000 kare ~2,6 GB (uint8) eder. Okurken küçültmek belleği korur.
                    Sonuçtaki PreprocessedVideo.scale = 1 / downscale olur; original_size orijinal
                    (genişlik, yükseklik) değerini taşır. quality None bırakılır (kalite kontrolü Ali'de).
        max_frames: en fazla bu kadar kare okunur (None = hepsi); testler ve hızlı önizleme için.

    Zaman damgaları: her kare için cv2.CAP_PROP_POS_MSEC okunur (RSK-03: değişken FPS'li videoda
    kare numarası / FPS yanlış olur). İlk kare 0 sn olacak şekilde kaydırılır. Okunan damgalar
    kesin artan değilse (bazı kodekler 0 döndürür) kare numarası / FPS kullanılır.

    Hatalar: dosya yoksa FileNotFoundError, açılamıyorsa veya hiç kare okunamıyorsa ValueError.
    """
    path = Path(path)
    if downscale < 1:
        raise ValueError(f"downscale en az 1 olmalı, verilen: {downscale}")
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames pozitif olmalı, verilen: {max_frames}")
    if not path.exists():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Video açılamadı (bozuk dosya veya desteklenmeyen biçim): {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    stamps: list[float] = []
    original_size: tuple[int, int] | None = None
    try:
        while max_frames is None or len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            if original_size is None:
                original_size = (gray.shape[1], gray.shape[0])        # (genişlik, yükseklik)
            if downscale > 1:
                size = (max(1, gray.shape[1] // downscale), max(1, gray.shape[0] // downscale))
                gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            frames.append(gray)
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"Videodan hiç kare okunamadı: {path}")
    if fps <= 0:
        # Kapsayıcı FPS yazmamışsa okunan damgalardan tahmin edilir; o da olmazsa 30 varsayılır.
        diffs = np.diff(stamps)
        fps = float(1.0 / np.median(diffs)) if len(diffs) and np.median(diffs) > 0 else 30.0

    timestamps = np.asarray(stamps, dtype=np.float64)
    if len(timestamps) > 1 and not np.all(np.diff(timestamps) > 0):
        timestamps = np.arange(len(frames), dtype=np.float64) / fps
    timestamps = timestamps - timestamps[0]

    return PreprocessedVideo(
        frames=np.stack(frames).astype(np.uint8, copy=False),
        timestamps=timestamps,
        fps=fps,
        original_size=original_size,
        source_path=str(path),
        scale=1.0 / downscale,
    )
