import numpy as np
import pytest

from daphniavision.heart.heatmap import compute_heatmap


def test_heatmap_highlights_heart_over_eye_and_noise():
    fps = 30.0
    duration_s = 12.0
    n_frames = int(fps * duration_s)
    h, w = 128, 128
    t = np.arange(n_frames, dtype=np.float32) / fps

    rng = np.random.default_rng(123)
    drift = 8.0 * np.sin(2.0 * np.pi * 0.1 * t)[:, None, None]
    video = rng.normal(130.0, 6.0, size=(n_frames, h, w)).astype(np.float32) + drift

    yy, xx = np.ogrid[:h, :w]
    heart_mask = ((yy - 36) ** 2 + (xx - 44) ** 2) <= 9**2
    eye_mask = ((yy - 92) ** 2 + (xx - 88) ** 2) <= 9**2

    # Kalp: 2.5 Hz (150 BPM) -> 0.5-9.0 Hz bandı içinde
    heart_signal = (30.0 * np.sin(2.0 * np.pi * 2.5 * t)).astype(np.float32)[:, None]
    # Göz: 13.5 Hz -> kalp bandı dışında
    eye_signal = (30.0 * np.sin(2.0 * np.pi * 13.5 * t)).astype(np.float32)[:, None]

    video[:, heart_mask] += heart_signal
    video[:, eye_mask] += eye_signal

    scale = 0.5
    hm = compute_heatmap(video, fps=fps, freq_min=0.5, freq_max=9.0, scale=scale)

    assert hm.shape == (int(h * scale), int(w * scale))
    assert hm.dtype == np.float32
    assert np.all(np.isfinite(hm))
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0

    # Ölçeklenmiş koordinatlar: kalp (18, 22), göz (46, 44)
    heart_patch = hm[15:21, 19:25].mean()
    eye_patch = hm[43:49, 41:47].mean()
    bg_patch = hm[0:10, 0:10].mean()

    assert heart_patch > eye_patch
    assert heart_patch > bg_patch


def test_heatmap_with_variable_timestamps():
    fps = 30.0
    duration_s = 10.0
    raw_n = 320
    rng = np.random.default_rng(7)

    dt = rng.uniform(0.025, 0.042, size=raw_n)
    dt[0] = 0.0
    ts = np.cumsum(dt)
    ts = ts / ts[-1] * duration_s

    h, w = 64, 64
    video = rng.normal(100.0, 4.0, size=(raw_n, h, w)).astype(np.float32)

    yy, xx = np.ogrid[:h, :w]
    heart_mask = ((yy - 20) ** 2 + (xx - 20) ** 2) <= 6**2
    other_mask = ((yy - 45) ** 2 + (xx - 45) ** 2) <= 6**2

    heart_signal = (25.0 * np.sin(2.0 * np.pi * 3.0 * ts)).astype(np.float32)[:, None]
    other_signal = (25.0 * np.sin(2.0 * np.pi * 11.0 * ts)).astype(np.float32)[:, None]

    video[:, heart_mask] += heart_signal
    video[:, other_mask] += other_signal

    hm = compute_heatmap(video, fps=fps, scale=0.5, timestamps_s=ts)

    assert hm.shape == (32, 32)
    assert hm.dtype == np.float32
    assert hm[9:12, 9:12].mean() > hm[21:24, 21:24].mean()


def test_heatmap_invalid_inputs():
    valid_frames = np.zeros((10, 16, 16), dtype=np.uint8)

    with pytest.raises(ValueError):
        compute_heatmap(valid_frames[:1], fps=30.0)

    with pytest.raises(ValueError):
        compute_heatmap(valid_frames, fps=0.0)

    with pytest.raises(ValueError):
        compute_heatmap(valid_frames, fps=30.0, scale=1.5)