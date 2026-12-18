"""Ön işleme testleri: video okuma, CLAHE, görüntü sabitleme ve kalite kontrolü.

Sentetik veriler bu dosyada üretilir (ortak conftest.py'ye dokunmamak için).
FFmpeg gerektiren testler FFmpeg kurulu değilse atlanır.

Sorumlu: Ali
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from daphniavision import config  # noqa: E402
from daphniavision.preprocessing import (  # noqa: E402
    enhance,
    preprocess,
    quality,
    release,
    stabilize,
    video_io,
)
from daphniavision.schemas import (  # noqa: E402
    WELL_LABELS,
    AnalysisType,
    ExperimentMeta,
    VideoInfo,
    WellAssignment,
)

H, W, N, FPS = 120, 160, 40, 30.0


# ---------------------------------------------------------------------------
# Sentetik veri
# ---------------------------------------------------------------------------


def texture(h: int = H, w: int = W, seed: int = 0) -> np.ndarray:
    """Hizalama için belirgin dokulu gri görüntü."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 256, (h, w)).astype(np.float32), (0, 0), 2.0)
    img = (img - img.min()) / (img.max() - img.min()) * 200 + 25
    return img.astype(np.uint8)


def shifted(img: np.ndarray, dx: float, dy: float, angle: float = 0.0) -> np.ndarray:
    """İçeriği (dx, dy) kadar kaydırır ve merkez etrafında döndürür."""
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[0, 2] += dx
    m[1, 2] += dy
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def write_video(path: Path, frames: np.ndarray, fps: float = FPS) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (frames.shape[2], frames.shape[1]))
    assert writer.isOpened(), "VideoWriter açılamadı"
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Ön işleme/pipeline klasörlerini geçici klasöre yönlendirir (data/ kirlenmesin)."""
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "NORMALIZED_DIR", tmp_path / "normalized")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    return tmp_path


@pytest.fixture
def synthetic_video(tmp_path) -> Path:
    """Hafif kayan dokulu arka plan + ortada parlaklığı 4 Hz'de değişen 'kalp' lekesi."""
    base = texture()
    frames = []
    for i in range(N):
        f = shifted(base, dx=2 * np.sin(i / 6), dy=1.5 * np.cos(i / 7)).astype(np.float32)
        f[50:70, 70:90] += 25 * np.sin(2 * np.pi * 4 * i / FPS)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return write_video(tmp_path / "synthetic.avi", np.stack(frames))


def heart_meta() -> ExperimentMeta:
    return ExperimentMeta(AnalysisType.HEART, substance="", is_control=True)


def swim_meta() -> ExperimentMeta:
    return ExperimentMeta(
        AnalysisType.SWIMMING, substance="kafein",
        plate_map={w: WellAssignment(group="kontrol", is_control=True) for w in WELL_LABELS},
    )


# ---------------------------------------------------------------------------
# video_io
# ---------------------------------------------------------------------------


def test_probe_reads_basic_info(synthetic_video):
    info = video_io.probe(synthetic_video)
    assert info.fps == pytest.approx(FPS, rel=0.01)
    assert info.n_frames == N
    assert (info.width, info.height) == (W, H)
    assert not info.is_vfr


def test_read_frames_scale_and_timestamps(synthetic_video):
    frames, ts = video_io.read_frames(synthetic_video, scale=0.5)
    assert frames.shape == (N, H // 2, W // 2)
    assert frames.dtype == np.uint8
    assert ts.shape == (N,)
    assert ts[0] == 0.0
    assert np.all(np.diff(ts) > 0)
    assert ts[-1] == pytest.approx((N - 1) / FPS, abs=0.05)


def test_read_frames_memmap_matches_memory(synthetic_video, tmp_path):
    mem, _ = video_io.read_frames(synthetic_video, scale=0.5)
    mm, _ = video_io.read_frames(synthetic_video, scale=0.5, out_path=tmp_path / "frames.u8")
    assert isinstance(mm, np.memmap)
    np.testing.assert_array_equal(np.asarray(mm), mem)
    del mm


def test_read_frames_crop_before_scale(synthetic_video):
    frames, _ = video_io.read_frames(synthetic_video, crop=(10, 20, 80, 60), scale=0.5)
    assert frames.shape == (N, 30, 40)


def test_read_frames_step_and_max_frames(synthetic_video):
    frames, ts = video_io.read_frames(synthetic_video, step=2, max_frames=10)
    assert frames.shape[0] == 10
    assert ts[1] == pytest.approx(2 / FPS, abs=0.01)


def test_iter_frames_chunks_match_read_frames(synthetic_video):
    full, ts_full = video_io.read_frames(synthetic_video, scale=0.5)
    chunks = list(video_io.iter_frames(synthetic_video, scale=0.5, chunk_size=16))
    assert [c[0].shape[0] for c in chunks] == [16, 16, 8]
    np.testing.assert_array_equal(np.concatenate([c[0] for c in chunks]), full)
    np.testing.assert_allclose(np.concatenate([c[1] for c in chunks]), ts_full, atol=1e-3)


def test_needs_normalization_rules():
    base = dict(path="x", fps=30.0, n_frames=10, duration_s=1.0, width=10, height=10)
    assert video_io.needs_normalization(VideoInfo(**base, codec="h264"))[0] is False
    assert video_io.needs_normalization(VideoInfo(**base, codec="h264", is_vfr=True))[0] is True
    assert video_io.needs_normalization(VideoInfo(**base, codec="prores"))[0] is True
    assert video_io.nominal_fps(29.97) == 30.0
    assert video_io.nominal_fps(59.4) == 60.0


def test_vfr_detection_from_timestamps():
    cfr = np.arange(100) / 30.0
    vfr = np.cumsum(np.r_[0, np.random.default_rng(1).uniform(0.02, 0.05, 99)])
    assert video_io._vfr_stats(cfr)[0] is False
    assert video_io._vfr_stats(vfr)[0] is True


@pytest.mark.skipif(not video_io.ffmpeg_available(), reason="FFmpeg kurulu değil")
def test_normalize_produces_cfr_h264(synthetic_video, isolated_dirs):
    out = video_io.normalize(synthetic_video, force=True)
    assert out.suffix == ".mp4" and out.exists()
    info = video_io.probe(out)
    assert info.codec == "h264"
    assert not info.is_vfr
    assert video_io.normalize(synthetic_video, force=True) == out  # önbellek


# ---------------------------------------------------------------------------
# stabilize (yalnızca global)
# ---------------------------------------------------------------------------


def _shift_sequence(shifts: list[tuple[float, float]]) -> np.ndarray:
    base = texture()
    return np.stack([shifted(base, dx, dy) for dx, dy in shifts])


def test_stabilize_phase_recovers_known_shifts():
    shifts = [(0, 0)] + [(float(dx), float(-dx) / 2) for dx in np.linspace(-6, 6, 12)]
    frames = _shift_sequence(shifts)
    original = frames.copy()
    res = stabilize.stabilize(frames, method="phase", estimate_scale=1.0, estimate_with_clahe=False,
                              reference_frames=1)
    expected = np.array(shifts)
    np.testing.assert_allclose(res.motion[:, :2], expected, atol=0.5)
    assert res.method == "phase" and not res.failed.any()
    # Hizalanmış kareler referansa yakın olmalı (kenarlar hariç)
    core = (slice(15, -15), slice(15, -15))
    before = np.abs(original[:, core[0], core[1]].astype(float) - original[0][core]).mean()
    after = np.abs(frames[:, core[0], core[1]].astype(float) - frames[0][core]).mean()
    assert after < before * 0.3


def test_stabilize_with_default_estimation_settings():
    shifts = [(0, 0)] * 3 + [(4.0, 2.0)] * 5
    frames = _shift_sequence(shifts)
    res = stabilize.stabilize(frames, method="phase", reference_frames=3)
    np.testing.assert_allclose(res.motion[3:, :2], [[4.0, 2.0]] * 5, atol=1.0)


def test_stabilize_keeps_local_heartbeat_signal():
    """Global hizalama yerel parlaklık değişimini (kalp atımı) silmemeli."""
    base = texture().astype(np.float32)
    signal = 30 * np.sin(2 * np.pi * 4 * np.arange(60) / 60.0)
    frames = []
    for i, s in enumerate(signal):
        f = base.copy()
        f[50:70, 70:90] += s
        frames.append(shifted(np.clip(f, 0, 255).astype(np.uint8), dx=3 * np.sin(i / 8), dy=0))
    frames = np.stack(frames)
    stabilize.stabilize(frames, method="phase")
    measured = frames[:, 55:65, 75:85].mean(axis=(1, 2))
    assert np.corrcoef(measured, signal)[0, 1] > 0.98


def test_stabilize_ecc_handles_rotation():
    base = texture()
    frames = np.stack([base] + [shifted(base, 1.0, -1.0, angle=1.5)] * 4)
    res = stabilize.stabilize(frames.copy(), method="ecc", estimate_scale=1.0, estimate_with_clahe=False,
                              reference_frames=1)
    assert res.method == "ecc"
    assert np.all(np.abs(np.abs(res.motion[1:, 2]) - 1.5) < 0.3)


def test_stabilize_auto_chooses_phase_without_rotation():
    frames = _shift_sequence([(0, 0)] + [(2.0, 1.0)] * 40)
    res = stabilize.stabilize(frames, method="auto", reference_frames=1)
    assert res.method == "phase"


def test_stabilize_rejects_unknown_method():
    with pytest.raises(ValueError):
        stabilize.stabilize(_shift_sequence([(0, 0)]), method="optical_flow")


# ---------------------------------------------------------------------------
# enhance (CLAHE)
# ---------------------------------------------------------------------------


def test_clahe_returns_copy_and_keeps_input():
    frames = np.stack([texture(seed=i) // 4 + 60 for i in range(3)]).astype(np.uint8)
    original = frames.copy()
    out = enhance.apply_clahe(frames)
    np.testing.assert_array_equal(frames, original)
    assert out.shape == frames.shape and out.dtype == np.uint8
    assert out.std() > frames.std()  # kontrast arttı


def test_clahe_refuses_to_overwrite_frames():
    frames = np.stack([texture()] * 2)
    with pytest.raises(ValueError):
        enhance.apply_clahe(frames, out=frames)


# ---------------------------------------------------------------------------
# quality
# ---------------------------------------------------------------------------


def test_quality_flags_dark_bright_and_blur():
    frames = np.stack([texture(seed=i) for i in range(12)])
    frames[3] = 5
    frames[5] = 252
    frames[8] = cv2.GaussianBlur(frames[8], (0, 0), 6)
    flags = quality.frame_quality(frames, analysis_scale=1.0)
    assert np.flatnonzero(flags.too_dark).tolist() == [3]
    assert np.flatnonzero(flags.too_bright).tolist() == [5]
    assert 8 in np.flatnonzero(flags.blurry)
    assert flags.sharpness is not None and flags.sharpness.shape == (12,)


def test_mark_out_of_frame_from_motion():
    flags = quality.frame_quality(np.stack([texture()] * 4), analysis_scale=1.0)
    motion = np.array([[0, 0, 0], [1, 1, 0], [50, 0, 0], [0, 0, 0]], dtype=np.float32)
    failed = np.array([False, False, False, True])
    quality.mark_out_of_frame(flags, motion, failed, (W, H))
    assert flags.out_of_frame.tolist() == [False, False, True, True]


def test_video_warnings_low_fps_and_short():
    info = VideoInfo(path="x", fps=15.0, n_frames=75, duration_s=5.0, width=W, height=H)
    flags = quality.frame_quality(np.stack([texture()] * 3), analysis_scale=1.0)
    codes = {w.code for w in quality.video_warnings(info, AnalysisType.HEART, flags, timestamp_source="fps")}
    assert {"low_fps", "short_recording", "timestamps_estimated"} <= codes


def test_29_97_fps_is_not_called_low():
    """Telefonlar 30 yerine 29,97 FPS kaydeder. Buna "düşük" deyip ekranda "30.0" yazmak
    kullanıcıya çelişkili görünüyordu; kıl payı farklar uyarı üretmemeli."""
    info = VideoInfo(path="x", fps=29.97, n_frames=1200, duration_s=40.0, width=W, height=H)
    flags = quality.frame_quality(np.stack([texture()] * 3), analysis_scale=1.0)
    codes = {w.code for w in quality.video_warnings(info, AnalysisType.HEART, flags)}
    assert "low_fps" not in codes
    assert "below_recommended_fps" in codes        # 60 önerilir, bunu söylemeye devam


def test_low_fps_message_shows_the_real_number():
    """Uyarı metni yuvarlanmış değeri değil gerçek kare hızını göstermeli."""
    info = VideoInfo(path="x", fps=24.4, n_frames=600, duration_s=24.6, width=W, height=H)
    flags = quality.frame_quality(np.stack([texture()] * 3), analysis_scale=1.0)
    message = next(w.message for w in quality.video_warnings(info, AnalysisType.HEART, flags)
                   if w.code == "low_fps")
    assert "24.4" in message


# ---------------------------------------------------------------------------
# preprocess() uçtan uca
# ---------------------------------------------------------------------------


def test_preprocess_heart_memmap_clahe_and_release(synthetic_video, isolated_dirs):
    work = isolated_dirs / "run1" / "work"
    stages: list[str] = []
    video = preprocess(synthetic_video, heart_meta(), lambda f, s: stages.append(s), work_dir=work)

    assert isinstance(video.frames, np.memmap)
    assert video.frames.shape == (N, H // 2, W // 2)
    assert video.scale == 0.5
    assert not video.frames.flags.writeable  # hatlar kareleri değiştiremez
    assert video.frames_enhanced is not None and video.frames_enhanced.shape == video.frames.shape
    assert not np.array_equal(np.asarray(video.frames_enhanced), np.asarray(video.frames))
    assert video.motion is not None and video.motion.shape == (N, 3)
    assert video.quality is not None and len(video.quality.blurry) == N
    assert video.timestamps[0] == 0.0 and np.all(np.diff(video.timestamps) > 0)
    assert video.original_size == (W, H)
    assert video.settings["stab_method_used"] in ("phase", "ecc")
    assert {"video_bilgisi", "kare_okuma", "kalite_kontrolu", "sabitleme", "clahe"} <= set(stages)
    assert video.to_original_px(10, 10) == (20.0, 20.0)

    files = [Path(p) for p in video.temp_files]
    assert all(p.exists() for p in files)
    left = release(video)
    assert left == []
    assert not any(p.exists() for p in files)


def test_preprocess_swimming_has_no_clahe(synthetic_video, isolated_dirs):
    video = preprocess(synthetic_video, swim_meta(), work_dir=isolated_dirs / "run2" / "work")
    try:
        assert video.frames_enhanced is None
        assert video.settings["clahe"] is False
        assert video.enhanced_or_raw is video.frames
    finally:
        release(video)


def test_preprocess_in_memory_option(synthetic_video, isolated_dirs):
    video = preprocess(synthetic_video, heart_meta(), use_memmap=False, clahe=False, stabilize_frames=False)
    assert not isinstance(video.frames, np.memmap)
    assert video.motion is None and video.temp_files == []
