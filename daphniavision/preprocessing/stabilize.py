"""Görüntü sabitleme (yalnızca GLOBAL hizalama).

Canlının veya telefonun kayması sonucu oluşan hareketi düzeltir; tüm kareleri referans kareye hizalar.
Böylece vücut hareketi sahte bir kalp atışı sinyali üretmez (RSK-02) ve yüzmede kuyucuk maskeleri yerinde kalır.

KURAL (ekip kararı): Görüntünün tamamı birlikte kaydırılır/döndürülür. Bölge bölge (yerel, optik akışla)
düzeltme YAPILMAZ; aksi halde kalbin kendi kasılması da "düzeltilip" ölçülecek sinyal silinebilir.

Yöntemler:
  "phase" : cv2.phaseCorrelate, yalnızca öteleme (hızlı; yüzmenin ve kalbin varsayılanı)
  "ecc"   : cv2.findTransformECC MOTION_EUCLIDEAN, öteleme + dönme
  "auto"  : örnek karelerde ECC ile dönme ölçülür; |açı| eşiği aşarsa "ecc", değilse "phase"

Hareket, karelerin küçültülmüş (ve isteğe bağlı CLAHE'li) geçici kopyasında ölçülür; bulunan dönüşüm
CLAHE'SİZ tam karelere uygulanır. Referans = ilk iyi karelerin medyanı.

motion[i] = (dx, dy, açı): i. karenin içeriğinin referansa göre yer değiştirmesi (piksel, `frames` ölçeğinde; derece).

Sorumlu: Ali
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from daphniavision import config
from daphniavision.preprocessing.enhance import apply_clahe_frame

_PROGRESS_EVERY = 100
METHODS = ("phase", "ecc", "auto")


@dataclass
class StabilizationResult:
    motion: np.ndarray
    """(n, 3) float32: dx, dy (piksel), açı (derece)."""
    failed: np.ndarray
    """(n,) bool: hizalanamayan kareler (önceki karenin dönüşümü uygulandı)."""
    method: str
    """Gerçekte kullanılan yöntem ('phase' veya 'ecc')."""


def _cv2() -> Any:
    import cv2

    return cv2


class _Estimator:
    """Küçültülmüş (ve isteğe bağlı CLAHE'li) float32 kopyalar üzerinde hareket ölçer."""

    def __init__(self, frame_shape: tuple[int, int], estimate_scale: float, with_clahe: bool) -> None:
        cv2 = _cv2()
        h, w = frame_shape
        self.scale = float(estimate_scale)
        self.size = (max(16, int(round(w * self.scale))), max(16, int(round(h * self.scale))))
        # Küçültme yuvarlaması nedeniyle gerçek ölçek eksenlere göre biraz farklı olabilir.
        self.sx, self.sy = self.size[0] / w, self.size[1] / h
        self.with_clahe = with_clahe
        self.window = cv2.createHanningWindow(self.size, cv2.CV_32F)

    def prepare(self, frame: np.ndarray) -> np.ndarray:
        cv2 = _cv2()
        small = np.asarray(frame)
        if (small.shape[1], small.shape[0]) != self.size:
            small = cv2.resize(small, self.size, interpolation=cv2.INTER_AREA)
        if self.with_clahe:
            small = apply_clahe_frame(small)
        return small.astype(np.float32)

    def phase(self, ref: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray, float]:
        """Öteleme: tam ölçekte ters eşleme matrisi (2x3) ve güven değeri."""
        (dx, dy), response = _cv2().phaseCorrelate(ref, cur, self.window)
        return np.array([[1, 0, dx / self.sx], [0, 1, dy / self.sy]], dtype=np.float32), float(response)

    def ecc(self, ref: np.ndarray, cur: np.ndarray, init_full: np.ndarray) -> np.ndarray:
        """Öteleme + dönme: tam ölçekte ters eşleme matrisi (2x3). Yakınsamazsa cv2.error fırlatır."""
        cv2 = _cv2()
        warp = init_full.copy()
        warp[0, 2] *= self.sx
        warp[1, 2] *= self.sy
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, config.STAB_ECC_ITERATIONS, config.STAB_ECC_EPS)
        _, warp = cv2.findTransformECC(ref, cur, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 5)
        warp = warp.astype(np.float32)
        warp[0, 2] /= self.sx
        warp[1, 2] /= self.sy
        return warp


def _to_motion(warp: np.ndarray) -> tuple[float, float, float]:
    angle = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
    return float(warp[0, 2]), float(warp[1, 2]), angle


def _reference(frames: np.ndarray, est: _Estimator, valid: np.ndarray | None, k: int) -> np.ndarray:
    n = frames.shape[0]
    candidates = np.flatnonzero(valid) if valid is not None and valid.any() else np.arange(n)
    idx = candidates[: max(1, k)]
    return np.median(np.stack([est.prepare(frames[i]) for i in idx]), axis=0).astype(np.float32)


def _choose_auto(frames: np.ndarray, est: _Estimator, ref: np.ndarray) -> str:
    """Örnek karelerde dönme ölçer; anlamlı dönme varsa 'ecc', yoksa 'phase'."""
    cv2 = _cv2()
    n = frames.shape[0]
    max_angle = 0.0
    for i in range(0, n, max(1, config.STAB_AUTO_SAMPLE_EVERY)):
        cur = est.prepare(frames[i])
        init, _ = est.phase(ref, cur)
        try:
            warp = est.ecc(ref, cur, init)
        except cv2.error:
            continue
        max_angle = max(max_angle, abs(_to_motion(warp)[2]))
        if max_angle > config.STAB_AUTO_ROTATION_DEG:
            return "ecc"
    return "phase"


def stabilize(
    frames: np.ndarray,
    *,
    method: str = "phase",
    estimate_scale: float | None = None,
    estimate_with_clahe: bool | None = None,
    reference_frames: int | None = None,
    valid: np.ndarray | None = None,
    out: np.ndarray | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> StabilizationResult:
    """Kareleri referansa global olarak hizalar.

    frames : (n, H, W) uint8 (CLAHE'siz). out verilmezse kareler YERİNDE (frames üzerine) hizalanır;
             np.memmap için bu, ek disk/RAM gerektirmez.
    valid  : (n,) bool; referans seçiminde yalnızca bu kareler kullanılır (kalite bayraklarından).
    """
    cv2 = _cv2()
    if method not in METHODS:
        raise ValueError(f"Geçersiz sabitleme yöntemi: {method} (seçenekler: {METHODS})")
    if frames.ndim != 3:
        raise ValueError(f"frames (n, H, W) olmalı, gelen: {frames.shape}")
    n, h, w = frames.shape
    target = frames if out is None else out
    est = _Estimator(
        (h, w),
        config.STAB_ESTIMATE_SCALE if estimate_scale is None else estimate_scale,
        config.STAB_ESTIMATE_WITH_CLAHE if estimate_with_clahe is None else estimate_with_clahe,
    )
    ref = _reference(frames, est, valid, reference_frames or config.STAB_REFERENCE_FRAMES)
    used = _choose_auto(frames, est, ref) if method == "auto" else method

    motion = np.zeros((n, 3), dtype=np.float32)
    failed = np.zeros(n, dtype=bool)
    prev = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

    for i in range(n):
        cur = est.prepare(frames[i])
        warp, response = est.phase(ref, cur)
        ok = response >= config.STAB_MIN_PHASE_RESPONSE
        if used == "ecc":
            try:
                warp = est.ecc(ref, cur, warp if ok else prev)
                ok = True
            except cv2.error:
                ok = False
        if not ok:
            warp = prev
            failed[i] = True
        motion[i] = _to_motion(warp)
        target[i] = cv2.warpAffine(
            np.asarray(frames[i]), warp, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )
        prev = warp
        if progress is not None and (i + 1) % _PROGRESS_EVERY == 0:
            progress((i + 1) / n, "sabitleme")

    if hasattr(target, "flush"):
        target.flush()
    if progress is not None:
        progress(1.0, "sabitleme")
    return StabilizationResult(motion=motion, failed=failed, method=used)
