"""Video okuma ve standartlaştırma.

- probe()      : ffprobe ile FPS, kare sayısı, süre, çözünürlük, codec, döndürme ve GERÇEK kare zamanlarını okur;
                 kare aralıklarından değişken kare hızını (VFR) tespit eder. FFmpeg yoksa OpenCV'ye düşer.
- normalize()  : FFmpeg ile sabit FPS'li H.264 .mp4 üretir. YALNIZCA gerektiğinde (VFR ya da güvenli olmayan codec)
                 çalışır; sonuç data/processed/normalized/ altında önbelleğe alınır, aynı video tekrar dönüştürülmez.
- read_frames(): kareleri gri tonlu, küçültülmüş (scale) ve isteğe bağlı kırpılmış (crop) olarak okur;
                 (frames, timestamps) döndürür. out_path verilirse kareler diske np.memmap olarak yazılır.
                 Vahit/Mustafa'nın cv2.VideoCapture tabanlı geçici okuyucularının yerine geçer.
- iter_frames(): aynı okumayı parça parça (chunk) yapar.

Zaman damgaları önceliği: ffprobe paket zamanları -> OpenCV CAP_PROP_POS_MSEC -> kare_no / FPS.
Kırpma (x, y, w, h) orijinal piksel cinsindendir ve küçültmeden ÖNCE uygulanır.

Sorumlu: Ali
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from daphniavision import config
from daphniavision.schemas import VideoInfo

Crop = tuple[int, int, int, int]
_PROGRESS_EVERY = 50


class VideoReadError(RuntimeError):
    """Video okunamadı, bilgi alınamadı veya dönüştürülemedi."""


@dataclass
class FrameReadResult:
    """read_video() çıktısı: kareler, zaman damgaları ve okumanın ayrıntıları."""

    frames: np.ndarray
    timestamps: np.ndarray
    timestamp_source: str
    """'ffprobe', 'opencv' veya 'fps' (tahmini)."""
    source_size: tuple[int, int]
    """Çözülen karenin kırpma/küçültme öncesi (genişlik, yükseklik) boyutu."""
    crop: Crop | None
    scale: float
    step: int


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - ortam hatası
        raise VideoReadError("OpenCV kurulu değil: pip install -r requirements.txt") from exc
    return cv2


def ffmpeg_available() -> bool:
    return shutil.which(config.FFMPEG_BIN) is not None


def ffprobe_available() -> bool:
    return shutil.which(config.FFPROBE_BIN) is not None


def _run(cmd: list[str], timeout: float | None = None) -> str:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout or config.FFMPEG_TIMEOUT_S, check=False,
        )
    except FileNotFoundError as exc:
        raise VideoReadError(f"Program bulunamadı: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise VideoReadError(f"{Path(cmd[0]).name} zaman aşımına uğradı ({exc.timeout} s)") from exc
    if proc.returncode != 0:
        raise VideoReadError(f"{Path(cmd[0]).name} hata verdi: {proc.stderr.strip()[-500:]}")
    return proc.stdout


def _parse_rate(text: str | None) -> float:
    """'30000/1001' veya '30' biçimindeki kare hızını float'a çevirir; geçersizse 0."""
    if not text:
        return 0.0
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            return float(num) / float(den) if float(den) else 0.0
        return float(text)
    except ValueError:
        return 0.0


def _vfr_stats(times: np.ndarray) -> tuple[bool, float | None]:
    """Kare zamanlarından (is_vfr, değişkenlik katsayısı) hesaplar."""
    if times is None or len(times) < 3:
        return False, None
    intervals = np.diff(times)
    intervals = intervals[intervals > 0]
    if len(intervals) < 2:
        return False, None
    cv = float(intervals.std() / intervals.mean())
    gap = float(intervals.max() / np.median(intervals))
    return (cv > config.PREPROC_VFR_CV_THRESHOLD or gap > config.PREPROC_VFR_GAP_FACTOR), cv


def _clip_crop(crop: Crop | None, width: int, height: int) -> Crop | None:
    if crop is None:
        return None
    x, y, w, h = (int(round(v)) for v in crop)
    x, y = max(0, x), max(0, y)
    w, h = min(w, width - x), min(h, height - y)
    if w <= 0 or h <= 0:
        raise VideoReadError(f"Kırpma alanı kare dışında: {crop} (kare {width}x{height})")
    return x, y, w, h


def _out_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


# ---------------------------------------------------------------------------
# Video bilgisi
# ---------------------------------------------------------------------------


def probe(path: str | Path, *, with_frame_times: bool = True) -> VideoInfo:
    """Video bilgisini okur. ffprobe varsa onu, yoksa OpenCV'yi kullanır (o durumda VFR tespit edilemez)."""
    path = Path(path)
    if not path.exists():
        raise VideoReadError(f"Video dosyası bulunamadı: {path}")
    if ffprobe_available():
        return _probe_ffprobe(path, with_frame_times)
    return _probe_opencv(path)


def probe_frame_times(path: str | Path) -> np.ndarray | None:
    """ffprobe ile video paketlerinin sunum zamanlarını (saniye, sıralı, ilk kare 0) okur."""
    if not ffprobe_available():
        return None
    out = _run([config.FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)])
    values: list[float] = []
    for line in out.splitlines():
        token = line.strip().split(",")[0]
        if not token or token == "N/A":
            continue
        try:
            t = float(token)
        except ValueError:
            continue
        if t >= 0:  # negatif zamanlı paketler (düzenleme listesi) çözücü tarafından atılır
            values.append(t)
    if not values:
        return None
    times = np.sort(np.asarray(values, dtype=np.float64))
    return times - times[0]


def _probe_ffprobe(path: Path, with_frame_times: bool) -> VideoInfo:
    out = _run([
        config.FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration"
        ":stream_tags=rotate:stream_side_data=rotation:format=duration",
        "-of", "json", str(path),
    ])
    data = json.loads(out or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise VideoReadError(f"Dosyada video akışı yok: {path.name}")
    s = streams[0]

    rotation = 0
    tag_rot = (s.get("tags") or {}).get("rotate")
    if tag_rot is not None:
        rotation = int(float(tag_rot))
    for sd in s.get("side_data_list") or []:
        if "rotation" in sd:
            rotation = int(float(sd["rotation"]))
    width, height = int(s.get("width") or 0), int(s.get("height") or 0)
    if abs(rotation) % 180 == 90:
        width, height = height, width

    fps = _parse_rate(s.get("avg_frame_rate")) or _parse_rate(s.get("r_frame_rate"))
    duration = float(s.get("duration") or (data.get("format") or {}).get("duration") or 0.0)

    frame_times = probe_frame_times(path) if with_frame_times else None
    if frame_times is not None and len(frame_times) > 1:
        n_frames = len(frame_times)
        if fps <= 0:
            fps = (n_frames - 1) / float(frame_times[-1]) if frame_times[-1] > 0 else 0.0
        if duration <= 0 and fps > 0:
            duration = float(frame_times[-1] + 1.0 / fps)
    else:
        n_frames = int(s.get("nb_frames") or 0) or int(round(duration * fps))
    is_vfr, cv = _vfr_stats(frame_times) if frame_times is not None else (False, None)
    if fps <= 0:
        raise VideoReadError(f"Kare hızı okunamadı: {path.name}")

    return VideoInfo(
        path=str(path), fps=float(fps), n_frames=int(n_frames), duration_s=float(duration),
        width=width, height=height, codec=str(s.get("codec_name") or ""), rotation=rotation,
        is_vfr=bool(is_vfr), frame_interval_cv=cv, source="ffprobe", frame_times=frame_times,
    )


def _probe_opencv(path: Path) -> VideoInfo:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoReadError(f"Video açılamadı: {path.name}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    finally:
        cap.release()
    if fps <= 0:
        raise VideoReadError(f"Kare hızı okunamadı: {path.name}")
    codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip().lower()
    codec = {"avc1": "h264", "h264": "h264", "hvc1": "hevc", "hev1": "hevc", "mp4v": "mpeg4",
             "mjpg": "mjpeg"}.get(codec, codec)
    return VideoInfo(path=str(path), fps=fps, n_frames=n, duration_s=n / fps if fps else 0.0,
                     width=width, height=height, codec=codec, source="opencv")


# ---------------------------------------------------------------------------
# Normalizasyon (FFmpeg)
# ---------------------------------------------------------------------------


def needs_normalization(info: VideoInfo) -> tuple[bool, str]:
    """Videonun FFmpeg ile sabit FPS'e çevrilmesi gerekiyor mu? (karar, gerekçe)."""
    if info.is_vfr:
        return True, "değişken kare hızı (VFR)"
    if info.codec and info.codec.lower() not in config.PREPROC_SAFE_CODECS:
        return True, f"codec '{info.codec}' güvenli listede değil"
    return False, ""


def nominal_fps(fps: float) -> float:
    """Ölçülen FPS'i %3 yakınındaki standart değere (24, 25, 30, 60...) yuvarlar; yoksa 3 ondalığa yuvarlar.

    FFmpeg'in fps filtresi zamanı korur (kareyi tekrarlar/atar), bu yüzden yuvarlama süreyi bozmaz.
    """
    for std in config.PREPROC_STANDARD_FPS:
        if abs(fps - std) / std <= 0.03:
            return std
    return round(fps, 3)


def _file_key(path: Path) -> str:
    """Dosyanın hızlı içerik özeti (boyut + ilk ve son 4 MB). Normalizasyon önbelleği için."""
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode())
    chunk = 4 * 1024 * 1024
    with path.open("rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def normalize(
    path: str | Path,
    info: VideoInfo | None = None,
    *,
    force: bool = False,
    out_dir: str | Path | None = None,
    timeout: float | None = None,
) -> Path:
    """Gerekiyorsa videoyu sabit FPS'li H.264 .mp4'e çevirir ve okunacak dosyanın yolunu döndürür.

    Gerekmiyorsa (ve force=False ise) orijinal yolu döndürür. Sonuç önbelleğe alınır.
    """
    path = Path(path)
    info = info or probe(path)
    need, reason = needs_normalization(info)
    if not (need or force):
        return path
    if not ffmpeg_available():
        raise VideoReadError(f"Video sabit FPS'e çevrilmeli ({reason or 'zorunlu'}) ama FFmpeg kurulu değil.")

    fps = nominal_fps(info.fps)
    out_dir = Path(out_dir or config.NORMALIZED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{_file_key(path)}_{fps:g}fps.mp4"
    if out.exists() and out.stat().st_size > 0:
        return out

    tmp = out.with_name(out.stem + ".part.mp4")
    _run([
        config.FFMPEG_BIN, "-y", "-v", "error", "-i", str(path),
        "-map", "0:v:0", "-vf", f"fps={fps:g}",
        "-c:v", "libx264", "-crf", str(config.PREPROC_NORMALIZE_CRF),
        "-preset", config.PREPROC_NORMALIZE_PRESET, "-pix_fmt", "yuv420p",
        "-an", "-movflags", "+faststart", str(tmp),
    ], timeout=timeout)
    tmp.replace(out)
    return out


# ---------------------------------------------------------------------------
# Kare okuma
# ---------------------------------------------------------------------------


def _iter_raw(
    path: Path, scale: float, crop: Crop | None, step: int, max_frames: int | None,
) -> Iterator[tuple[int, np.ndarray, float, tuple[int, int], Crop | None]]:
    """(kare_no, gri_kare, pos_ms, kaynak_boyut, kırpma) üretir."""
    cv2 = _cv2()
    if scale <= 0:
        raise ValueError("scale pozitif olmalı")
    if step < 1:
        raise ValueError("step en az 1 olmalı")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoReadError(f"Video açılamadı: {path.name}")
    try:
        idx, kept = 0, 0
        size: tuple[int, int] | None = None
        out_size: tuple[int, int] | None = None
        used_crop: Crop | None = None
        while True:
            if step > 1 and idx % step != 0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            if size is None:
                size = (gray.shape[1], gray.shape[0])
                used_crop = _clip_crop(crop, *size)
                cw, ch = (used_crop[2], used_crop[3]) if used_crop else size
                out_size = _out_size(cw, ch, scale)
            if used_crop:
                x, y, w, h = used_crop
                gray = gray[y:y + h, x:x + w]
            if out_size != (gray.shape[1], gray.shape[0]):
                gray = cv2.resize(gray, out_size, interpolation=cv2.INTER_AREA)
            yield idx, np.ascontiguousarray(gray, dtype=np.uint8), pos_ms, size, used_crop
            kept += 1
            idx += 1
            if max_frames is not None and kept >= max_frames:
                break
    finally:
        cap.release()


def _resolve_timestamps(
    indices: np.ndarray, pos_ms: np.ndarray, frame_times: np.ndarray | None, fps: float | None,
    total_decoded: int | None,
) -> tuple[np.ndarray, str]:
    """Okunan karelerin zamanlarını en güvenilir kaynaktan seçer."""
    if frame_times is not None and len(indices) and indices[-1] < len(frame_times):
        count_ok = total_decoded is None or (
            abs(total_decoded - len(frame_times)) <= config.PREPROC_TIMESTAMP_COUNT_TOLERANCE
        )
        if count_ok:
            ts = frame_times[indices].astype(np.float64)
            return ts - ts[0], "ffprobe"
    if len(pos_ms) > 1 and np.all(np.diff(pos_ms) > 0):
        ts = pos_ms.astype(np.float64) / 1000.0
        return ts - ts[0], "opencv"
    if not fps:
        raise VideoReadError("Kare zamanları belirlenemedi (FPS bilinmiyor)")
    return indices.astype(np.float64) / float(fps), "fps"


def read_video(
    path: str | Path,
    *,
    scale: float = 1.0,
    crop: Crop | None = None,
    step: int = 1,
    max_frames: int | None = None,
    out_path: str | Path | None = None,
    frame_times: np.ndarray | None = None,
    fps: float | None = None,
    expected_frames: int | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> FrameReadResult:
    """Kareleri okur ve ayrıntılı sonuç döndürür (preprocess() bunu kullanır).

    out_path verilirse kareler ham uint8 olarak bu dosyaya yazılır ve np.memmap (mode='r+') döner;
    böylece 3 dakikalık yüzme videosu bile RAM'e sığar.
    frame_times/fps verilmezse ffprobe ile okunur.
    """
    path = Path(path)
    if frame_times is None and fps is None:
        info = probe(path)
        frame_times, fps, expected_frames = info.frame_times, info.fps, expected_frames or info.n_frames
    total = max(1, int(expected_frames or 0)) // max(1, step) if expected_frames else None

    indices: list[int] = []
    pos: list[float] = []
    frames_list: list[np.ndarray] = []
    shape_hw: tuple[int, int] | None = None
    size: tuple[int, int] = (0, 0)
    used_crop: Crop | None = None
    last_idx = -1

    sink = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sink = out_path.open("wb")
    try:
        for idx, gray, pos_ms, size, used_crop in _iter_raw(path, scale, crop, step, max_frames):
            if shape_hw is None:
                shape_hw = gray.shape
            if sink is not None:
                sink.write(gray.tobytes())
            else:
                frames_list.append(gray)
            indices.append(idx)
            pos.append(pos_ms)
            last_idx = idx
            if progress is not None and len(indices) % _PROGRESS_EVERY == 0:
                frac = min(len(indices) / total, 0.99) if total else 0.5
                progress(frac, "kare_okuma")
    finally:
        if sink is not None:
            sink.close()

    if not indices:
        if out_path is not None:
            Path(out_path).unlink(missing_ok=True)
        raise VideoReadError(f"Videodan hiç kare okunamadı: {path.name}")

    n = len(indices)
    if sink is not None:
        frames = np.memmap(out_path, dtype=np.uint8, mode="r+", shape=(n, *shape_hw))
    else:
        frames = np.stack(frames_list)

    full_read = max_frames is None
    ts, source = _resolve_timestamps(
        np.asarray(indices), np.asarray(pos), frame_times, fps, (last_idx + 1) if full_read else None,
    )
    if progress is not None:
        progress(1.0, "kare_okuma")
    return FrameReadResult(frames=frames, timestamps=ts, timestamp_source=source, source_size=size,
                           crop=used_crop, scale=scale, step=step)


def read_frames(
    path: str | Path,
    *,
    scale: float = 1.0,
    crop: Crop | None = None,
    step: int = 1,
    max_frames: int | None = None,
    out_path: str | Path | None = None,
    frame_times: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Kareleri okur: (frames (n, H, W) uint8 gri, timestamps (n,) float64 saniye, ilk kare 0).

    Geçici okuyucuların yerine geçen sade arayüz. Ayrıntı gerekiyorsa read_video() kullanın.
    """
    res = read_video(path, scale=scale, crop=crop, step=step, max_frames=max_frames,
                     out_path=out_path, frame_times=frame_times)
    return res.frames, res.timestamps


def iter_frames(
    path: str | Path,
    *,
    scale: float = 1.0,
    crop: Crop | None = None,
    step: int = 1,
    chunk_size: int = 256,
    frame_times: np.ndarray | None = None,
    fps: float | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Kareleri parça parça üretir: her parça (frames (k, H, W) uint8, timestamps (k,) saniye).

    Zamanlar ilk karenin zamanına göredir. frame_times verilmezse ffprobe ile okunur.
    """
    path = Path(path)
    if frame_times is None and fps is None:
        info = probe(path)
        frame_times, fps = info.frame_times, info.fps
    t0: float | None = None
    buf: list[np.ndarray] = []
    times: list[float] = []
    for idx, gray, pos_ms, _size, _crop in _iter_raw(path, scale, crop, step, None):
        if frame_times is not None and idx < len(frame_times):
            t = float(frame_times[idx])
        elif pos_ms > 0 or idx == 0:
            t = pos_ms / 1000.0
        else:
            t = idx / float(fps or 1.0)
        if t0 is None:
            t0 = t
        buf.append(gray)
        times.append(t - t0)
        if len(buf) >= chunk_size:
            yield np.stack(buf), np.asarray(times)
            buf, times = [], []
    if buf:
        yield np.stack(buf), np.asarray(times)
