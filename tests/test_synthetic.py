# Sentetik veri üreteçlerinin testleri.
# Neden "testin testi"? Diğer testler bu üreteçlerin verdiği "doğru cevaplara" güveniyor.
# Üreteç yanlışsa (ör. 63 BPM dediği sinyal aslında 70 BPM ise) bütün testler yanlış sonuç verir.

import numpy as np
import pytest

from synthetic import make_heart_signal


def _fft_peak_hz(values, fps, lo_hz=0.5):
    """lo_hz üstündeki en güçlü frekansı bulur (testler için basit yardımcı)."""
    x = values - values.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fps)
    band = freqs >= lo_hz
    return freqs[band][spec[band].argmax()]


def test_lengths_are_consistent(heart_signal):
    assert len(heart_signal.values) == len(heart_signal.timestamps) == 2000
    assert heart_signal.timestamps[1] - heart_signal.timestamps[0] == pytest.approx(1 / 30)


@pytest.mark.parametrize("bpm", [40, 63, 120, 240, 420])
def test_fft_peak_matches_bpm(heart_signal_factory, bpm):
    """Sinyalin baskın frekansı istenen BPM'e çözünürlük (1/süre) kadar yakın olmalı."""
    sig = heart_signal_factory(bpm=bpm)
    resolution_bpm = 60.0 / (len(sig.values) / sig.fps)       # 66,7 sn -> 0,9 BPM
    assert _fft_peak_hz(sig.values, sig.fps) * 60 == pytest.approx(bpm, abs=resolution_bpm)


def test_beat_count_matches_duration(heart_signal_factory):
    sig = heart_signal_factory(bpm=63, ibi_cv=0.0)
    expected = 63 / 60 * (2000 / 30)                          # ~70 atım
    assert abs(sig.beat_count - expected) <= 1


def test_signal_peaks_at_beat_times(heart_signal_factory):
    """Gürültüsüz sinyalde her atım anında sinyal tepe (~1) yapmalı."""
    sig = heart_signal_factory(noise_std=0, drift=0)
    frames = np.round(sig.beat_times * sig.fps).astype(int)
    frames = frames[frames < len(sig.values)]
    assert np.all(sig.values[frames] > 0.95)


def test_skipped_beats_reduce_count_and_silence_signal(heart_signal_factory):
    normal = heart_signal_factory(noise_std=0, drift=0, seed=3)
    skipped = heart_signal_factory(noise_std=0, drift=0, skipped_beats=2, seed=3)
    assert skipped.beat_count == normal.beat_count - 2
    assert len(skipped.pause_times) == 2
    for t in skipped.pause_times:
        frame = int(round(t * skipped.fps))
        assert abs(skipped.values[frame]) < 0.05              # duraksamada kasılma yok


def test_ibi_variability_matches_cv(heart_signal_factory):
    sig = heart_signal_factory(bpm=63, ibi_cv=0.1, n_frames=30 * 600, seed=1)   # 10 dk: istatistik otursun
    ibi = np.diff(sig.beat_times)
    assert ibi.std() / ibi.mean() == pytest.approx(0.1, abs=0.02)


def test_same_seed_is_reproducible(heart_signal_factory):
    a = heart_signal_factory(seed=7)
    b = heart_signal_factory(seed=7)
    c = heart_signal_factory(seed=8)
    assert np.array_equal(a.values, b.values)
    assert not np.array_equal(a.values, c.values)
