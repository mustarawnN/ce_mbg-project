# Kalp modülü (görüntü tarafı) testleri: geçici video okuyucu, ısı haritasının kalbi bulması,
# otomatik/elle ROI, sinyal çıkarma ve sentetik videodan BPM'e uçtan uca akış.
# Testler koddan ÖNCE yazıldı: fonksiyonlar yazılana kadar SKIPPED görünürler (bkz. conftest.py).
# Eşikler, depoya girmeyen bir deneme koduyla ölçülen değerlere pay bırakılarak seçildi;
# ölçülen değerler ilgili testin yanında yazıyor.
# Sorumlu: Mustafa

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy import ndimage
from scipy.signal import detrend as sp_detrend

from daphniavision import config
from daphniavision.analysis.heart_analysis import analyze_heart_signal
from daphniavision.heart.heatmap import Heatmap, compute_heatmap
from daphniavision.heart.roi import auto_roi, circle_roi, polygon_roi
from daphniavision.heart.signal_extract import (
    RoiNotFoundError,
    extract_heart_signal,
    mean_intensity,
    optical_flow_signal,
    signal_snr,
)
from video_helpers import read_video
from daphniavision.schemas import HeartSignal, PreprocessedVideo, QualityFlags
from synthetic import make_heart_video

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = ROOT / "data" / "raw" / "1-Cardiac physiology comparison" / "1-Cardiac physiology comparison"


@lru_cache(maxsize=None)
def _video(**kw):
    """Aynı ayarlarla üretilen videoyu önbellekte tutar (her test için yeniden üretmek yavaş).
    Testler dönen dizileri DEĞİŞTİRMEMELİ."""
    return make_heart_video(**kw)


def _no_heart(seed=0):
    """Kalbi ve bozucusu olmayan video: yalnız doku + ışık kayması + gürültü (kalp görünmüyor durumu)."""
    return _video(beat_amplitude=0.0, size_pulse=0.0, distractor_depth=0.0, seed=seed)


def _precision(roi, truth):
    """ROI'nin ne kadarı gerçekten kalbin üzerinde (0-1)."""
    return (roi & truth).sum() / roi.sum()


def _recall(roi, truth):
    """Kalbin ne kadarı ROI tarafından kapsanıyor (0-1)."""
    return (roi & truth).sum() / truth.sum()


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean()


# ---------------------------------------------------------------------------
# 4.1 Video okuma — testlerin yardımcısı (tests/video_helpers.py), Ali'nin ön işlemesini kullanır.
#     Kalp hattının geçici okuyucusu (heart/video_reader.py) ön işleme gelince silindi.
# ---------------------------------------------------------------------------

@pytest.fixture
def small_video_file(tmp_path, heart_video):
    """Sentetik videonun ilk 45 karesini diske yazar (MJPG .avi; OpenCV her kurulumda yazabiliyor)."""
    path = tmp_path / "kucuk.avi"
    h, w = heart_video.frames.shape[1:]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    assert writer.isOpened()
    for frame in heart_video.frames[:45]:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def test_read_video_returns_gray_frames_and_real_timestamps(small_video_file, heart_video):
    pre = read_video(small_video_file)
    assert isinstance(pre, PreprocessedVideo)
    assert pre.frames.shape == (45, 128, 160)          # gri tonlu: renk kanalı yok
    assert pre.fps == pytest.approx(30.0)
    assert pre.timestamps[0] == pytest.approx(0.0)
    assert np.allclose(pre.timestamps, np.arange(45) / 30.0, atol=0.002)
    # MJPG kayıplı sıkıştırır; görüntü yine de aynı kalmalı (ölçülen fark < 1 gri)
    diff = np.abs(pre.frames.astype(float) - heart_video.frames[:45].astype(float)).mean()
    assert diff < 3.0


def test_read_video_downscale_and_max_frames(small_video_file):
    pre = read_video(small_video_file, downscale=2, max_frames=10)
    assert pre.frames.shape == (10, 64, 80)
    assert pre.scale == pytest.approx(0.5)
    assert pre.original_size == (160, 128)
    assert len(pre.timestamps) == 10


def test_read_video_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_video(tmp_path / "yok.mp4")


# ---------------------------------------------------------------------------
# 4.2 Isı haritası — heart/heatmap.py
# ---------------------------------------------------------------------------

def test_heatmap_shape_and_range(heart_video):
    hm = compute_heatmap(heart_video.frames, heart_video.fps)
    assert isinstance(hm, Heatmap)
    assert hm.values.shape == heart_video.frames.shape[1:]
    assert hm.values.min() >= 0.0 and hm.values.max() <= 1.0


@pytest.mark.parametrize("bpm", [40, 63, 120])
def test_heatmap_frequency_is_the_heart_rate(bpm):
    # 20 sn kayıtta FFT çözünürlüğü 3 BPM (config.py); ölçülen: 39, 63, 120
    video = _video(bpm=bpm)
    hm = compute_heatmap(video.frames, video.fps)
    assert hm.freq_hz * 60 == pytest.approx(bpm, abs=3.0)


def test_heatmap_heart_is_bright_background_is_dark(heart_video):
    # Ölçülen: kalp ortalaması ~0,71, arka plan ~0,05
    hm = compute_heatmap(heart_video.frames, heart_video.fps).values
    background = ~heart_video.heart_mask & ~heart_video.distractor_mask
    assert hm[heart_video.heart_mask].mean() > 5 * hm[background].mean()


@pytest.mark.parametrize(
    "kw",
    [
        {},                                     # yavaş bozucu (bağırsak gibi, 0,25 Hz)
        {"distractor_freq_hz": 3.3},            # hızlı bozucu (göz gibi, 3,3 Hz: bandın İÇİNDE)
        {"distractor_freq_hz": 3.3, "distractor_depth": 60.0, "distractor_amplitude_px": 8.0},
    ],
    ids=["bagirsak", "goz", "buyuk_goz"],
)
def test_heatmap_ignores_the_distractor(kw):
    # Ölçülen: bozucu bölgesi ~0,00, kalp ~0,71
    video = _video(**kw)
    hm = compute_heatmap(video.frames, video.fps).values
    assert hm[video.distractor_mask].mean() < 0.2 * hm[video.heart_mask].mean()


def test_heatmap_downscale_keeps_frame_resolution(heart_video):
    hm = compute_heatmap(heart_video.frames, heart_video.fps, downscale=2).values
    assert hm.shape == heart_video.frames.shape[1:]
    assert hm[heart_video.heart_mask].mean() > 5 * hm[~heart_video.heart_mask].mean()


# ---------------------------------------------------------------------------
# 4.3 Kalp bölgesi (ROI) — heart/roi.py
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_auto_roi_lands_on_the_heart_not_the_distractor(seed):
    # Kalbin yeri ve yönü her tohumda farklı. Ölçülen: kesinlik ~0,69, kapsama 1,0, bozucuyla kesişim 0.
    # Kesinlik 1 değil: kalp atarken dinlenme alanının biraz dışına taşıyor, harita da yumuşatılıyor.
    video = _video(seed=seed)
    roi = auto_roi(compute_heatmap(video.frames, video.fps).values)
    assert roi is not None and roi.dtype == bool
    assert _precision(roi, video.heart_mask) > 0.55
    assert _recall(roi, video.heart_mask) > 0.85
    assert not (roi & video.distractor_mask).any()
    cx, cy = _centroid(roi)
    assert np.hypot(cx - video.heart_center[0], cy - video.heart_center[1]) < 4.0


def test_auto_roi_is_a_single_region(heart_video):
    roi = auto_roi(compute_heatmap(heart_video.frames, heart_video.fps).values)
    _, n_parts = ndimage.label(roi)
    assert n_parts == 1


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_auto_roi_with_camera_jitter_stays_inside_the_heart(seed):
    # 1 piksel titreme: arka plan dokusu da titrer, harita zayıflar (ölçülen tepe 0,46-0,61).
    # ROI küçülebilir ama kalbin DIŞINA düşmemeli (ölçülen kesinlik 0,63-0,84).
    video = _video(jitter_px=1.0, seed=seed)
    roi = auto_roi(compute_heatmap(video.frames, video.fps).values)
    assert roi is not None
    assert _precision(roi, video.heart_mask) > 0.5


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_auto_roi_returns_none_when_no_heart_is_visible(seed):
    # Kalp görünmüyorsa (odak dışı, kadraj dışı) sahte bir bölge uydurmamalı; site elle çizim ister.
    # Ölçülen yumuşatılmış tepe: 0,01-0,03 (eşik 0,2).
    video = _no_heart(seed)
    assert auto_roi(compute_heatmap(video.frames, video.fps).values) is None


def test_circle_roi_area_and_center():
    roi = circle_roi((100, 120), center=(60, 50), radius=10)
    assert roi.shape == (100, 120) and roi.dtype == bool
    assert roi[50, 60]                                   # dizi [y, x]; merkez (x=60, y=50)
    assert roi.sum() == pytest.approx(np.pi * 10**2, rel=0.05)


def test_circle_roi_is_clipped_at_the_border():
    roi = circle_roi((100, 120), center=(0, 0), radius=10)
    assert 0 < roi.sum() < np.pi * 10**2 / 2            # yalnız çeyreği görüntü içinde


@pytest.mark.parametrize("center, radius", [((60, 50), 0), ((60, 50), -3), ((500, 500), 10)])
def test_circle_roi_rejects_invalid_input(center, radius):
    with pytest.raises(ValueError):
        circle_roi((100, 120), center=center, radius=radius)


def test_polygon_roi_square():
    roi = polygon_roi((100, 120), np.array([[10, 20], [29, 20], [29, 39], [10, 39]]))
    assert roi.dtype == bool
    assert roi.sum() == 400                             # 20 x 20, kenarlar dahil
    assert roi[20, 10] and roi[39, 29] and not roi[19, 10]


def test_polygon_roi_outside_image_raises():
    with pytest.raises(ValueError):
        polygon_roi((100, 120), np.array([[200, 200], [210, 200], [210, 210]]))


# ---------------------------------------------------------------------------
# 4.4 Sinyal çıkarma — heart/signal_extract.py
# ---------------------------------------------------------------------------

def test_mean_intensity_hand_example():
    frames = np.zeros((3, 4, 4), np.uint8)
    frames[0, :2, :2] = 10
    frames[1, :2, :2] = [[10, 20], [30, 40]]
    frames[2] = 255                                     # ROI dışı değerler sonucu etkilememeli
    frames[2, :2, :2] = 0
    mask = np.zeros((4, 4), bool)
    mask[:2, :2] = True
    assert np.allclose(mean_intensity(frames, mask), [10.0, 25.0, 0.0])


def test_mean_intensity_follows_the_heartbeat(heart_video):
    # Ölçülen r = 1,00 (kalbin gerçek maskesiyle)
    values = mean_intensity(heart_video.frames, heart_video.heart_mask)
    assert values.shape == (heart_video.frames.shape[0],)
    assert np.corrcoef(sp_detrend(values), heart_video.signal.values)[0, 1] > 0.95


@pytest.mark.parametrize("seed", [0, 1])
def test_optical_flow_follows_size_change(seed):
    # Parlaklığı değişmeyen, yalnız büyüyüp küçülen kalp: optik akış bunu yakalamalı.
    # Ölçülen r = 0,91-0,97. Yavaş çalışır (~1,5 sn / 600 kare).
    video = _video(beat_amplitude=0.0, seed=seed)
    values = optical_flow_signal(video.frames, video.heart_mask)
    assert values.shape == (video.frames.shape[0],)
    assert values[0] == 0.0
    assert np.corrcoef(sp_detrend(values), video.signal.values)[0, 1] > 0.85


def test_signal_snr_prefers_clean_signal():
    t = np.arange(600) / 30.0
    rng = np.random.default_rng(0)
    clean = np.sin(2 * np.pi * 1.05 * t) + 0.2 * rng.standard_normal(600)
    noisy = np.sin(2 * np.pi * 1.05 * t) + 2.0 * rng.standard_normal(600)
    noise = rng.standard_normal(600)
    assert signal_snr(clean, 30.0) > signal_snr(noisy, 30.0) > signal_snr(noise, 30.0)


def test_extract_heart_signal_auto(heart_video):
    sig = extract_heart_signal(heart_video.to_preprocessed())
    assert isinstance(sig, HeartSignal)
    assert len(sig.signal) == heart_video.frames.shape[0]
    assert np.array_equal(sig.timestamps, heart_video.timestamps)
    assert sig.roi_source == "auto"
    assert sig.method in ("mean_intensity", "optical_flow")
    assert sig.heatmap is not None and sig.heatmap.shape == heart_video.frames.shape[1:]
    assert sig.snr is not None and sig.snr > 0
    assert _precision(sig.roi_mask, heart_video.heart_mask) > 0.55


def test_extract_heart_signal_manual_roi(heart_video):
    mask = circle_roi(heart_video.frames.shape[1:], heart_video.heart_center, radius=10)
    sig = extract_heart_signal(heart_video.to_preprocessed(), roi_mask=mask, method="mean_intensity")
    assert sig.roi_source == "manual"
    assert sig.method == "mean_intensity"
    assert np.array_equal(sig.roi_mask, mask)
    assert np.allclose(sig.signal, mean_intensity(heart_video.frames, mask))


def test_extract_heart_signal_without_heart_asks_for_manual_roi():
    with pytest.raises(RoiNotFoundError):
        extract_heart_signal(_no_heart().to_preprocessed())


def test_extract_heart_signal_passes_frame_quality_flags(heart_video):
    pre = heart_video.to_preprocessed()
    pre.quality = QualityFlags.all_good(pre.n_frames)
    pre.quality.blurry[100:110] = True
    sig = extract_heart_signal(pre, method="mean_intensity")
    assert np.array_equal(sig.valid, ~pre.quality.bad_frames)


def test_extract_heart_signal_rejects_unknown_method(heart_video):
    with pytest.raises(ValueError):
        extract_heart_signal(heart_video.to_preprocessed(), method="frame_diff")


# ---------------------------------------------------------------------------
# Uçtan uca: sentetik video -> görüntü tarafı -> sinyal tarafı -> BPM
# (Aşama 4 "bitti" ölçütü: ROI gözün değil kalbin üzerine düşüyor ve BPM doğru çıkıyor.)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"bpm": 40},
        {"bpm": 120},
        {"distractor_freq_hz": 3.3},
        {"jitter_px": 1.0},
        {"beat_amplitude": 0.0},
    ],
    ids=["varsayilan", "40bpm", "120bpm", "goz", "titreme", "yalniz_buyume"],
)
def test_video_to_bpm(kw):
    # 20 sn kayıt -> ±3 BPM (FFT çözünürlüğü). Deneme kodunda hepsi tam doğru çıktı.
    video = _video(**kw)
    metrics = analyze_heart_signal(extract_heart_signal(video.to_preprocessed()))
    assert metrics.bpm == pytest.approx(video.bpm, abs=3.0)


def test_video_with_skipped_beats_to_bpm():
    video = make_heart_video(signal_kwargs={"skipped_beats": 2})
    metrics = analyze_heart_signal(extract_heart_signal(video.to_preprocessed()))
    assert metrics.bpm == pytest.approx(video.bpm, abs=3.0)
    assert metrics.pause_count is not None and metrics.pause_count >= 1


# ---------------------------------------------------------------------------
# Gerçek referans videolar (data/ git'e girmez; video yoksa test atlanır)
# ---------------------------------------------------------------------------
# Beklenen değerler elle sayım DEĞİL: 66,7 sn'lik videonun tamamından ölçülen kalp frekansı
# (video 1: ~61,5 BPM, video 15: ~68,5 BPM). Elle sayım CSV'si gelince (Aşama 7) onunla değişecek.
# Şimdilik amaç: görüntü tarafının gerçek videoda da kalbi bulup tutarlı sonuç verdiğini görmek.
# Burada ilk 600 kare (20 sn) kullanılıyor -> ±3 BPM. Ölçülen: 61,7 ve 68,7.

@pytest.mark.parametrize("number, expected_bpm", [(1, 61.5), (15, 68.5)])
def test_reference_video_to_bpm(number, expected_bpm):
    path = REFERENCE_DIR / f"LPlanLens20x Control {number}.mp4"
    if not path.exists():
        pytest.skip(f"referans video yok: {path.name}")
    pre = read_video(path, downscale=config.HEATMAP_DOWNSCALE, max_frames=600)
    metrics = analyze_heart_signal(extract_heart_signal(pre))
    assert metrics.bpm == pytest.approx(expected_bpm, abs=3.0)
    assert not metrics.needs_manual_check
