from __future__ import annotations

import numpy as np


def _resample_uniform(
    frames: np.ndarray,
    fps: float,
    timestamps_s: np.ndarray | None = None,
) -> np.ndarray:
    """Değişken zaman damgaları varsa kareleri sabit fps ızgarasına örnekler."""
    n_frames = frames.shape[0]
    if timestamps_s is None:
        return frames

    ts = np.asarray(timestamps_s, dtype=np.float64)
    if ts.ndim != 1 or ts.shape[0] != n_frames:
        raise ValueError("timestamps_s dizisi kare sayısıyla (T,) aynı uzunlukta olmalıdır.")
    if n_frames < 2 or ts[-1] <= ts[0]:
        return frames

    if np.any(np.diff(ts) <= 0):
        order = np.argsort(ts)
        ts = ts[order]
        frames = frames[order]
        keep = np.concatenate(([True], np.diff(ts) > 1e-9))
        ts = ts[keep]
        frames = frames[keep]
        if frames.shape[0] < 2:
            return frames

    duration = float(ts[-1] - ts[0])
    target_n = max(2, int(round(duration * fps)) + 1)
    uniform_t = np.linspace(float(ts[0]), float(ts[-1]), num=target_n, dtype=np.float64)

    orig_shape = frames.shape[1:]
    flat = frames.reshape(n_frames, -1)
    n_pix = flat.shape[1]
    resampled = np.empty((target_n, n_pix), dtype=np.float32)

    for j in range(n_pix):
        resampled[:, j] = np.interp(uniform_t, ts, flat[:, j]).astype(np.float32)

    return resampled.reshape((target_n, *orig_shape))


def compute_heatmap(
    frames: np.ndarray,
    fps: float,
    freq_min: float = 0.5,
    freq_max: float = 9.0,
    scale: float = 0.125,
    timestamps_s: np.ndarray | None = None,
) -> np.ndarray:
    """
    Her pikselin zaman içindeki parlaklık değişiminde kalp bandındaki (0.5-9.0 Hz)
    enerjinin toplam enerjiye oranını hesaplar.
    """
    if not isinstance(frames, np.ndarray) or frames.ndim != 3:
        raise ValueError("frames dizisi (T, H, W) boyutunda bir NumPy dizisi olmalıdır.")
    if frames.shape[0] < 2:
        raise ValueError("FFT için en az 2 kare gereklidir.")
    if fps <= 0:
        raise ValueError("fps pozitif bir sayı olmalıdır.")
    if not (0.0 < scale <= 1.0):
        raise ValueError("scale değeri (0, 1] aralığında olmalıdır.")
    if freq_min < 0 or freq_max <= freq_min:
        raise ValueError("Geçerli bir frekans aralığı (0 <= freq_min < freq_max) girin.")

    step = max(1, int(round(1.0 / scale))) if scale < 1.0 else 1
    small = frames[:, ::step, ::step].astype(np.float32, copy=False)

    series = _resample_uniform(small, fps=fps, timestamps_s=timestamps_s)

    mean_img = np.mean(series, axis=0, keepdims=True, dtype=np.float32)
    centered = series - mean_img

    n_samples = centered.shape[0]
    fft_coeffs = np.fft.rfft(centered, axis=0)
    power = (fft_coeffs.real ** 2 + fft_coeffs.imag ** 2).astype(np.float32)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fps)

    if n_samples > 1:
        if n_samples % 2 == 0:
            if power.shape[0] > 2:
                power[1:-1] *= 2.0
        else:
            if power.shape[0] > 1:
                power[1:] *= 2.0

    total_energy = np.sum(power, axis=0, dtype=np.float32)
    band_mask = (freqs >= freq_min) & (freqs <= freq_max)

    if np.any(band_mask):
        band_energy = np.sum(power[band_mask], axis=0, dtype=np.float32)
    else:
        band_energy = np.zeros_like(total_energy, dtype=np.float32)

    heatmap = np.zeros_like(total_energy, dtype=np.float32)
    valid = total_energy > 1e-12
    heatmap[valid] = band_energy[valid] / total_energy[valid]
    heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
    heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=1.0, neginf=0.0)

    return heatmap