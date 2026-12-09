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


def test_skipped_beats_reduce_count_and_rest_the_heart(heart_signal_factory):
    """Atlanan atımda kalp gevşek kalır: sinyal o döngü boyunca dalganın dip (dinlenme) seviyesinde."""
    normal = heart_signal_factory(noise_std=0, drift=0, seed=3)
    skipped = heart_signal_factory(noise_std=0, drift=0, skipped_beats=2, seed=3)
    assert skipped.beat_count == normal.beat_count - 2
    assert len(skipped.pause_times) == 2
    rest = normal.values.min()
    for t in skipped.pause_times:
        frame = int(round(t * skipped.fps))
        assert skipped.values[frame] == pytest.approx(rest, abs=0.02)   # kasılma yok, dipte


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


# ---------------------------------------------------------------------------
# Sentetik kalp videosu
# ---------------------------------------------------------------------------

from daphniavision.schemas import PreprocessedVideo  # noqa: E402


def _region_signal(video, mask):
    """Maskenin içindeki piksellerin kare kare ortalaması (1 boyutlu sinyal)."""
    return video.frames[:, mask].astype(np.float64).mean(axis=1)


def test_video_shape_and_type(heart_video):
    assert heart_video.frames.shape == (600, 128, 160)
    assert heart_video.frames.dtype == np.uint8
    assert len(heart_video.timestamps) == 600
    assert heart_video.heart_mask.shape == (128, 160)


def test_gray_levels_resemble_reference_video(heart_video):
    """1. referans videonun 1/8 ölçeğine yakın: arka plan ~115, kalp daha parlak, salınım küçük."""
    heart = _region_signal(heart_video, heart_video.heart_mask)
    assert 100 < heart_video.frames.mean() < 130
    assert heart.mean() > heart_video.frames.mean()
    assert 0.5 < heart.std() < 3.0


def test_heart_region_follows_signal(heart_video_factory):
    """Işık kayması yokken kalp bölgesinin parlaklığı, onu üreten sinyali neredeyse birebir izlemeli."""
    video = heart_video_factory(brightness_drift=0.0)
    heart = _region_signal(video, video.heart_mask)
    assert np.corrcoef(heart, video.signal.values)[0, 1] > 0.95


def test_light_drift_hides_signal_until_removed(heart_video):
    """%3'lük ışık kayması kalp sinyali kadar büyük (~2 gri seviyesi); ham ilişkiyi zayıflatır.
    Doğrusal eğilimi çıkarınca (detrend) ilişki geri gelir. Sinyal tarafındaki
    analysis/filtering.py'nin neden önce detrend yapacağını gösteren test."""
    heart = _region_signal(heart_video, heart_video.heart_mask)
    truth = heart_video.signal.values
    raw_r = np.corrcoef(heart, truth)[0, 1]
    t = heart_video.timestamps
    detrended = heart - np.polyval(np.polyfit(t, heart, 1), t)
    assert raw_r < 0.9
    assert np.corrcoef(detrended, truth)[0, 1] > 0.95


def test_heart_and_distractor_have_their_own_frequencies(heart_video_factory):
    """Kalp bölgesi kalp frekansında, bozucu kendi frekansında titreşmeli.
    Isı haritası testlerinde 'kalbi bozucudan ayırt et' sorusunun doğru cevabı bu."""
    video = heart_video_factory(bpm=63, distractor_freq_hz=3.3, seed=2)
    heart_hz = _fft_peak_hz(_region_signal(video, video.heart_mask), video.fps)
    distractor_hz = _fft_peak_hz(_region_signal(video, video.distractor_end_mask), video.fps)
    resolution = video.fps / len(video.frames)                  # 20 sn -> 0,05 Hz
    assert heart_hz == pytest.approx(63 / 60, abs=resolution)
    assert distractor_hz == pytest.approx(3.3, abs=resolution)


def test_moving_object_doubles_frequency_over_its_whole_path(heart_video_factory):
    """İleri-geri giden leke, yolunun tamamının ortalamasında 2 kat frekans üretir
    (ortadan her döngüde iki kez geçer). Isı haritası/ROI kodu için önemli bir tuzak:
    3,3 Hz'de oynayan bir göz 6,6 Hz'de de enerji üretir."""
    video = heart_video_factory(distractor_freq_hz=3.3, seed=2)
    whole_hz = _fft_peak_hz(_region_signal(video, video.distractor_mask), video.fps)
    assert whole_hz == pytest.approx(6.6, abs=video.fps / len(video.frames))


def test_heart_position_changes_with_seed(heart_video_factory):
    """Referans videolarda kalbin yeri değişiyor; sentetik videoda da değişmeli."""
    centers = {heart_video_factory(n_frames=10, seed=s).heart_center for s in range(5)}
    assert len(centers) == 5


def test_distractor_does_not_overlap_heart(heart_video_factory):
    for s in range(10):
        video = heart_video_factory(n_frames=5, seed=s)
        assert not (video.heart_mask & video.distractor_mask).any()


def test_jitter_moves_the_image(heart_video_factory):
    still = heart_video_factory(n_frames=150, noise_std=0, seed=1)
    shaky = heart_video_factory(n_frames=150, noise_std=0, jitter_px=2.0, seed=1)
    assert not np.array_equal(still.frames[100], shaky.frames[100])


def test_to_preprocessed_gives_valid_input(heart_video):
    pre = heart_video.to_preprocessed()
    assert isinstance(pre, PreprocessedVideo)
    assert pre.n_frames == 600
    assert pre.duration_s == pytest.approx(20.0)


def test_video_is_reproducible(heart_video_factory):
    a = heart_video_factory(n_frames=20, seed=5)
    b = heart_video_factory(n_frames=20, seed=5)
    assert np.array_equal(a.frames, b.frames)
