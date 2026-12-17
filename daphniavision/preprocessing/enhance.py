"""Kontrast iyileştirme (CLAHE).

Düşük kontrastlı mikroskop görüntülerinde kalp duvarını belirginleştirmek için CLAHE uygular.

KURAL (ekip kararı): CLAHE ana kareleri ASLA değiştirmez.
  - CLAHE'li kopya yalnızca kalp videolarında ve config.CLAHE_ENABLED açıkken üretilir
    (PreprocessedVideo.frames_enhanced). Isı haritası ve ekranda gösterim bunu kullanır.
  - BPM sinyali CLAHE'siz karelerden (PreprocessedVideo.frames) çıkarılır; çünkü CLAHE görüntüyü küçük
    bölgelere ayırıp her birinin parlaklığını ayrı ayarladığından atımın şiddetini bastırabilir.
  - Sabitleme, hareketi CLAHE'li geçici küçük bir kopyada ölçebilir (apply_clahe_frame); düzeltme yine
    CLAHE'siz karelere uygulanır.

Sorumlu: Ali
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from daphniavision import config

_PROGRESS_EVERY = 100


def _cv2() -> Any:
    import cv2

    return cv2


@lru_cache(maxsize=8)
def _clahe(clip_limit: float, tile_grid: tuple[int, int]) -> Any:
    return _cv2().createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(int(v) for v in tile_grid))


def apply_clahe_frame(
    frame: np.ndarray,
    *,
    clip_limit: float | None = None,
    tile_grid: tuple[int, int] | None = None,
) -> np.ndarray:
    """Tek bir gri (uint8) kareye CLAHE uygular ve YENİ bir dizi döndürür (girdi değişmez)."""
    if frame.dtype != np.uint8:
        raise ValueError("CLAHE uint8 gri kare bekler")
    clahe = _clahe(clip_limit if clip_limit is not None else config.CLAHE_CLIP_LIMIT,
                   tuple(tile_grid or config.CLAHE_TILE_GRID))
    return clahe.apply(np.ascontiguousarray(frame))


def apply_clahe(
    frames: np.ndarray,
    *,
    out: np.ndarray | None = None,
    clip_limit: float | None = None,
    tile_grid: tuple[int, int] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """(n, H, W) uint8 karelerin CLAHE'li KOPYASINI üretir.

    out: sonucun yazılacağı dizi (ör. diskteki np.memmap). Verilmezse bellekte yeni dizi açılır.
    Girdi karelerin üzerine yazmak yasaktır (out, frames ile aynı dizi olamaz).
    """
    if frames.ndim != 3:
        raise ValueError(f"frames (n, H, W) olmalı, gelen: {frames.shape}")
    if out is None:
        out = np.empty_like(frames)
    elif out is frames or np.may_share_memory(out, frames):
        raise ValueError("CLAHE ana karelerin üzerine yazılamaz; ayrı bir 'out' dizisi verin")
    elif out.shape != frames.shape:
        raise ValueError("out, frames ile aynı boyutta olmalı")
    n = frames.shape[0]
    for i in range(n):
        out[i] = apply_clahe_frame(frames[i], clip_limit=clip_limit, tile_grid=tile_grid)
        if progress is not None and (i + 1) % _PROGRESS_EVERY == 0:
            progress((i + 1) / n, "clahe")
    if hasattr(out, "flush"):
        out.flush()
    if progress is not None:
        progress(1.0, "clahe")
    return out
