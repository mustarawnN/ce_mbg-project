# Kalp sinyali analiz testleri: filtreleme, BPM doğruluğu, atım tespiti, ritim metrikleri,
# güvenilirlik skoru ve sinyal tarafının uçtan uca çalışması.
# Testler koddan ÖNCE yazıldı: fonksiyonlar henüz yazılmadığı için şimdilik SKIPPED görünürler;
# yazıldıkları an çalışmaya başlarlar (bkz. conftest.py'deki NotImplementedError kancası).
# Sorumlu: Mustafa

import numpy as np
import pytest

from daphniavision import config
from daphniavision.analysis.bpm import bpm_from_beats, detect_beats, estimate_bpm_fft, power_spectrum
from daphniavision.analysis.filtering import bandpass, clean_signal, detrend
from daphniavision.analysis.heart_analysis import analyze_heart_signal
from daphniavision.analysis.quality_score import quality_score
from daphniavision.analysis.rhythm import RhythmMetrics, rhythm_metrics
from daphniavision.schemas import AnalysisWarning, HeartMetrics, HeartSignal

FPS = 30.0
T = np.arange(2000) / FPS            # referans videolar gibi: 30 FPS, ~66,7 sn


def _sine(freq_hz, t=T):
    return np.sin(2 * np.pi * freq_hz * t)


def _middle(x):
    """Filtre kenar etkilerini dışarıda bırakmak için sinyalin ortadaki %80'i."""
    n = len(x)
    return x[n // 10: -n // 10]


def _to_heart_signal(sig):
    """Sentetik sinyali görüntü tarafının çıktısı gibi paketler."""
    mask = np.zeros((16, 16), bool)
    mask[4:8, 4:8] = True
    return HeartSignal(signal=sig.values, timestamps=sig.timestamps, fps=sig.fps, roi_mask=mask)


# ---------------------------------------------------------------------------
# 3.1 Trend kaldırma — analysis/filtering.py
# ---------------------------------------------------------------------------

def test_detrend_removes_linear_drift():
    ramp = 5.0 + 0.3 * T
    out = detrend(ramp, T)
    assert out.shape == ramp.shape
    assert np.abs(out).max() < 1e-6


def test_detrend_keeps_the_oscillation():
    out = detrend(_sine(1.05) + 0.2 * T, T)
    assert abs(out.mean()) < 0.05
    assert np.corrcoef(out, _sine(1.05))[0, 1] > 0.99


# ---------------------------------------------------------------------------
# 3.2 Band geçiren filtre — analysis/filtering.py
# ---------------------------------------------------------------------------

def test_bandpass_keeps_heart_frequency():
    out = bandpass(_sine(1.05), FPS)
    assert out.shape == T.shape
    assert _middle(out).std() / _middle(_sine(1.05)).std() > 0.9


def test_bandpass_keeps_a_slowed_heart():
    """Yüksek dozda madde kalbi yavaşlatabilir; 22 BPM (0,37 Hz) ölçülebilmeli (bant alt ucu 20 BPM)."""
    out = bandpass(_sine(22 / 60), FPS)
    assert _middle(out).std() / _middle(_sine(22 / 60)).std() > 0.7


@pytest.mark.parametrize("freq_hz", [0.1, 0.2, 13.0])
def test_bandpass_removes_out_of_band(freq_hz):
    """0,1-0,2 Hz: vücut kayması / bağırsak; 13 Hz: kamera gürültüsü. Bant 0,33-9 Hz."""
    out = bandpass(_sine(freq_hz), FPS)
    assert _middle(out).std() / _middle(_sine(freq_hz)).std() < 0.2


def test_bandpass_is_zero_phase():
    """Filtre sinyali zamanda kaydırmamalı; yoksa atım zamanları ve ritim bozulur."""
    x = _sine(1.05)
    out = bandpass(x, FPS)
    lags = np.arange(-10, 11)
    xc = [np.dot(_middle(np.roll(out, k)), _middle(x)) for k in lags]
    assert lags[int(np.argmax(xc))] == 0


def test_clean_signal_removes_drift_and_body_motion(heart_signal_factory):
    noisy = heart_signal_factory(drift=3.0, body_motion=2.0, noise_std=0.3, seed=4)
    truth = heart_signal_factory(drift=0.0, body_motion=0.0, noise_std=0.0, seed=4)
    out = clean_signal(noisy.values, noisy.timestamps, noisy.fps)
    assert np.corrcoef(_middle(out), _middle(truth.values))[0, 1] > 0.9


# ---------------------------------------------------------------------------
# 3.3 Frekanstan BPM — analysis/bpm.py
# ---------------------------------------------------------------------------

def test_power_spectrum_shape_and_peak():
    freqs, power = power_spectrum(_sine(1.05), FPS)
    assert freqs.shape == power.shape
    assert freqs[0] == 0 and freqs[-1] == pytest.approx(FPS / 2)
    assert freqs[int(np.argmax(power))] == pytest.approx(1.05, abs=FPS / len(T))


@pytest.mark.parametrize("bpm", [40, 63, 120, 240, 420])
def test_bpm_fft_accuracy_long_recording(heart_signal_factory, bpm):
    """66,7 sn kayıtta (referans videolar) hata <= 1 BPM; gürültü ve kayma varken."""
    sig = heart_signal_factory(bpm=bpm)
    assert estimate_bpm_fft(sig.values, sig.fps) == pytest.approx(bpm, abs=1.0)


@pytest.mark.parametrize("bpm", [63, 240])
def test_bpm_fft_accuracy_20s_recording(heart_signal_factory, bpm):
    """20 sn kayıtta (MBG protokolü) hata <= 3 BPM (yol haritasındaki ölçüt)."""
    sig = heart_signal_factory(bpm=bpm, n_frames=600)
    assert estimate_bpm_fft(sig.values, sig.fps) == pytest.approx(bpm, abs=3.0)


@pytest.mark.parametrize("harmonic", [0.35, 0.9, 1.5])
def test_bpm_fft_does_not_pick_the_harmonic(heart_signal_factory, harmonic):
    """Harmonik tuzağı: 2. harmonik temel tepeden güçlü olsa bile (1,5) temel frekans bulunmalı.
    Yanlış seçilirse sonuç 2 kat (126 BPM) çıkar."""
    sig = heart_signal_factory(bpm=63, harmonic=harmonic)
    assert estimate_bpm_fft(sig.values, sig.fps) == pytest.approx(63, abs=1.0)


def test_bpm_fft_ignores_slow_body_motion(heart_signal_factory):
    """Güçlü 0,2 Hz vücut kayması (12 BPM) kalp sanılmamalı."""
    sig = heart_signal_factory(bpm=63, body_motion=3.0)
    assert estimate_bpm_fft(sig.values, sig.fps) == pytest.approx(63, abs=1.0)


# ---------------------------------------------------------------------------
# 3.4 Atım tespiti — analysis/bpm.py
# ---------------------------------------------------------------------------

def _match_ratio(found, truth, tol_s):
    """Gerçek atımların kaçında tol_s içinde bir tespit var?"""
    return np.mean([np.min(np.abs(found - b)) <= tol_s for b in truth])


# Hata payları neden bu kadar:
#   - Atım sayısı ±2: filtre sinyalin baş/son kenarında sahte tepe üretebilir; 70 atımda ~%3.
#   - Zamanlama 0,15 sn: 30 FPS'te ~4 kare, atım aralığının (~0,95 sn) ~%16'sı. Kalp tepesi geniş
#     ve gürültülü olduğu için tepe birkaç kare kayabilir. Elle sayım da bu hassasiyette değildir.
# Bu sınırlar bir deneme koduyla geçilebilir olduğu doğrulanarak seçildi.
BEAT_COUNT_TOL = 2
BEAT_TIME_TOL_S = 0.15


def test_detect_beats_finds_every_beat(heart_signal_factory):
    sig = heart_signal_factory(bpm=63, ibi_cv=0.05, seed=2)
    clean = clean_signal(sig.values, sig.timestamps, sig.fps)
    beats = detect_beats(clean, sig.timestamps, bpm=63)
    assert np.all(np.diff(beats) > 0)
    assert abs(len(beats) - sig.beat_count) <= BEAT_COUNT_TOL
    assert _match_ratio(beats, sig.beat_times, tol_s=BEAT_TIME_TOL_S) >= 0.95


def test_detect_beats_skips_missing_beats(heart_signal_factory):
    """Atlanan atımın yerinde tepe yok; orada atım bulunmamalı."""
    sig = heart_signal_factory(bpm=63, skipped_beats=2, seed=2)
    clean = clean_signal(sig.values, sig.timestamps, sig.fps)
    beats = detect_beats(clean, sig.timestamps, bpm=63)
    assert abs(len(beats) - sig.beat_count) <= BEAT_COUNT_TOL
    for t in sig.pause_times:
        assert np.min(np.abs(beats - t)) > 0.3


def test_bpm_from_beats_regular():
    beats = np.arange(70) * (60 / 63)
    assert bpm_from_beats(beats) == pytest.approx(63, abs=0.1)


def test_bpm_from_beats_is_robust_to_one_pause():
    """Tek bir duraksama ortancayı (median) değiştirmez."""
    ibis = np.full(40, 60 / 63)
    ibis[20] *= 2
    beats = np.concatenate([[0.0], np.cumsum(ibis)])
    assert bpm_from_beats(beats) == pytest.approx(63, abs=0.1)


# ---------------------------------------------------------------------------
# 3.5 Ritim metrikleri — analysis/rhythm.py
# ---------------------------------------------------------------------------

def test_rhythm_hand_calculated_example():
    """Elle hesaplanabilen örnek. IBI = [1, 1, 1, 1, 2.5]
    ortalama 1,3; ortanca 1; duraksama eşiği 1,5 x 1 = 1,5 -> 1 duraksama
    ardışık farklar [0, 0, 0, 1.5] -> RMSSD = sqrt(1.5² / 4) = 0,75"""
    beats = np.array([0, 1, 2, 3, 4, 6.5])
    r = rhythm_metrics(beats)
    assert isinstance(r, RhythmMetrics)
    assert r.mean_ibi_s == pytest.approx(1.3)
    assert r.sd_ibi_s == pytest.approx(np.std([1, 1, 1, 1, 2.5]))
    assert r.cv == pytest.approx(r.sd_ibi_s / 1.3)
    assert r.rmssd_s == pytest.approx(0.75)
    assert r.pause_count == 1


def test_rhythm_pause_uses_median_not_mean():
    """IBI = [1, 1, 1, 1, 1.6]: ortancaya göre 1,6 > 1,5 -> duraksama.
    Ortalamaya göre olsaydı eşik 1,68 olurdu ve kaçırılırdı."""
    r = rhythm_metrics(np.array([0, 1, 2, 3, 4, 5.6]))
    assert r.pause_count == 1


def test_rhythm_regular_heart():
    r = rhythm_metrics(np.arange(70) * (60 / 63))
    assert r.cv < 0.01
    assert r.pause_count == 0


def test_rhythm_variability_matches_synthetic(heart_signal_factory):
    sig = heart_signal_factory(bpm=63, ibi_cv=0.1, n_frames=30 * 600, seed=1)
    assert rhythm_metrics(sig.beat_times).cv == pytest.approx(0.1, abs=0.03)


def test_rhythm_counts_skipped_beats(heart_signal_factory):
    sig = heart_signal_factory(bpm=63, skipped_beats=3, seed=5)
    assert rhythm_metrics(sig.beat_times).pause_count == 3


def test_rhythm_needs_at_least_three_beats():
    assert rhythm_metrics(np.array([0.0, 1.0])) is None
    assert rhythm_metrics(np.array([])) is None


def test_rhythm_without_the_signal_behaves_as_before():
    # Sinyal verilmezse kaçırılan atım aranmaz (eski davranış korunur).
    r = rhythm_metrics(np.array([0, 1, 2, 3, 4, 6.5]))
    assert r.missed_beat_count == 0
    assert r.pause_count == 1


def _signal_with_beats(beat_times, fps=30.0, duration=None, amplitude=1.0):
    """Verilen zamanlarda tepesi olan yapay sinyal (her atım bir çan eğrisi)."""
    duration = duration if duration is not None else float(beat_times[-1]) + 1.0
    t = np.arange(0, duration, 1 / fps)
    signal = np.zeros_like(t)
    for beat in beat_times:
        signal += amplitude * np.exp(-((t - beat) ** 2) / (2 * 0.05 ** 2))
    return t, signal


def test_missed_beat_is_recognised_from_the_signal():
    # Kalp düzenli atıyor ama program ortadaki atımı bulamamış: sinyalde o tepe DURUYOR.
    all_beats = np.arange(0, 10, 0.5)
    t, signal = _signal_with_beats(all_beats)
    found = np.delete(all_beats, [7, 12])              # iki atım tespit edilememiş
    r = rhythm_metrics(found, signal=signal, timestamps=t)
    assert r.missed_beat_count == 2
    assert r.pause_count == 0                          # duraklama değil, tespit hatası
    assert r.mean_ibi_s == pytest.approx(0.5, abs=0.02)
    assert r.cv < 0.05                                 # ritim gerçekte düzenli


def test_a_real_pause_is_still_a_pause():
    # Kalp gerçekten atlamış: sinyalde o aralıkta tepe YOK.
    beats = np.concatenate([np.arange(0, 5, 0.5), np.arange(6.0, 10, 0.5)])
    t, signal = _signal_with_beats(beats)
    r = rhythm_metrics(beats, signal=signal, timestamps=t)
    assert r.pause_count == 1
    assert r.missed_beat_count == 0


def test_rhythm_values_are_not_inflated_by_missed_beats():
    # Aynı kalp: biri tüm atımlarla, diğeri iki atımı eksik ölçülmüş. Ritim ölçüleri yakın çıkmalı.
    all_beats = np.arange(0, 20, 0.44)
    t, signal = _signal_with_beats(all_beats)
    full = rhythm_metrics(all_beats, signal=signal, timestamps=t)
    missing = rhythm_metrics(np.delete(all_beats, [10, 25]), signal=signal, timestamps=t)
    assert missing.cv == pytest.approx(full.cv, abs=0.05)
    assert missing.rmssd_s == pytest.approx(full.rmssd_s, abs=0.05)


def test_analysis_warns_about_missed_beats(heart_signal_factory):
    # Kullanıcı, ritim sayılarının kaçırılan atımlarla hesaplandığını bilmeli.
    from daphniavision.analysis.heart_analysis import analyze_heart_signal
    sig = heart_signal_factory(bpm=63, n_frames=30 * 60, seed=2)
    metrics = analyze_heart_signal(_to_heart_signal(sig))
    assert metrics.missed_beat_count >= 0               # alan her sonuçta var
    if metrics.missed_beat_count:
        assert "missed_beats" in {w.code for w in metrics.warnings}


def test_rhythm_uses_config_factor():
    assert rhythm_metrics(np.array([0, 1, 2, 3, 4, 5.6])).pause_count == 1
    assert config.RHYTHM_PAUSE_FACTOR == 1.5     # yukarıdaki örnekler bu eşiğe göre hesaplandı


# ---------------------------------------------------------------------------
# 3.6 Güvenilirlik skoru — analysis/quality_score.py
# ---------------------------------------------------------------------------

def test_quality_high_for_clean_signal(heart_signal_factory):
    sig = heart_signal_factory(bpm=63)
    clean = clean_signal(sig.values, sig.timestamps, sig.fps)
    q = quality_score(clean, sig.fps, bpm_fft=63.0, bpm_peaks=63.2)
    assert 0.7 < q <= 1.0


def test_quality_low_for_pure_noise():
    rng = np.random.default_rng(0)
    noise = bandpass(rng.standard_normal(len(T)), FPS)
    q = quality_score(noise, FPS, bpm_fft=150.0, bpm_peaks=210.0)
    assert 0.0 <= q < config.HEART_QUALITY_WARN_BELOW


def test_quality_drops_when_methods_disagree(heart_signal_factory):
    sig = heart_signal_factory(bpm=63)
    clean = clean_signal(sig.values, sig.timestamps, sig.fps)
    agree = quality_score(clean, sig.fps, bpm_fft=63.0, bpm_peaks=63.0)
    disagree = quality_score(clean, sig.fps, bpm_fft=63.0, bpm_peaks=95.0)
    assert disagree < agree


def test_quality_drops_with_bad_frames(heart_signal_factory):
    sig = heart_signal_factory(bpm=63)
    clean = clean_signal(sig.values, sig.timestamps, sig.fps)
    good = quality_score(clean, sig.fps, 63.0, 63.0, frame_ok=np.ones(len(clean), bool))
    half_bad = np.ones(len(clean), bool)
    half_bad[::2] = False
    bad = quality_score(clean, sig.fps, 63.0, 63.0, frame_ok=half_bad)
    assert bad < good


# ---------------------------------------------------------------------------
# Sinyal tarafı uçtan uca — analysis/heart_analysis.py
# ---------------------------------------------------------------------------

def test_analyze_heart_signal_end_to_end(heart_signal_factory):
    sig = heart_signal_factory(bpm=63, ibi_cv=0.05, seed=3)
    m = analyze_heart_signal(_to_heart_signal(sig))
    assert isinstance(m, HeartMetrics)
    assert m.bpm == pytest.approx(63, abs=1.0)
    assert m.bpm_disagreement < 3.0
    assert abs(m.beat_count - sig.beat_count) <= BEAT_COUNT_TOL
    assert m.ibi_mean_s is not None and m.pause_count is not None
    assert 0.0 <= m.reliability <= 1.0
    assert all(isinstance(w, AnalysisWarning) for w in m.warnings)
    assert not m.needs_manual_check


def test_analyze_heart_signal_flags_noise():
    rng = np.random.default_rng(1)
    noise = HeartSignal(signal=rng.standard_normal(len(T)), timestamps=T, fps=FPS,
                        roi_mask=np.ones((4, 4), bool))
    m = analyze_heart_signal(noise)
    assert m.needs_manual_check
