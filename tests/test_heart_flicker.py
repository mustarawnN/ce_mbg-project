# Işık titremesi tespiti testleri (daphniavision/heart/flicker.py).
# Bazı referans videolarda (Kontrol 13, 19, 20) görüntünün TAMAMI 3 Hz'de yanıp sönüyor (şebeke
# frekansı / sıkıştırma). Titreme kalp bölgesinde de göründüğü için program onu kalp atımı sanıp
# 540 BPM gibi imkânsız sonuçlar veriyordu. Program artık nedeni söylüyor: "ışık titremesi olabilir".
#
# Ölçüt: salınımın enerjisi kadranda TOPLANMIŞ mı, DAĞINIK mı? Kalp küçük bir organdır, enerji
# birkaç noktada toplanır; ışık titremesi kadranın her yerini etkiler, enerji yayılır.
# 22 gerçek videoda ölçülen (en güçlü %5 noktadaki enerji payı): titremelilerde %16-24,
# kalbin gerçekten attığı videolarda %50-90.
# Sorumlu: Vahit

import numpy as np
import pytest

from daphniavision import config
from daphniavision.analysis.bpm import estimate_bpm_fft
from daphniavision.heart.flicker import (
    Flicker,
    amplitude_at,
    amplitude_map,
    concentration,
    detect_flicker,
    flicker_warning,
)
from daphniavision.heart.signal_extract import extract_heart_signal
from daphniavision.schemas import Severity

FPS = 30.0


def _flickered(video, freq_hz=3.0, amplitude=6.0):
    """Videonun bütün karelerini verilen frekansta yanıp söndürür (ışık titremesi)."""
    frames = video.frames.astype(np.float64) + amplitude * np.sin(
        2 * np.pi * freq_hz * np.asarray(video.timestamps)
    )[:, None, None]
    return np.clip(frames, 0, 255).astype(np.uint8)


def _signal_of(video, frames=None):
    """Videonun kalp sinyali (titreme kontrolü bunun üzerinden yapılır)."""
    pre = video.to_preprocessed()
    if frames is not None:
        pre.frames = frames
    return pre.frames, extract_heart_signal(pre, method="mean_intensity")


# ---------------------------------------------------------------------------
# Yardımcılar: genlik ve toplanmışlık
# ---------------------------------------------------------------------------

def test_amplitude_at_measures_the_swing_of_a_known_wave():
    t = np.arange(0, 10, 1 / FPS)
    values = 100 + 5 * np.sin(2 * np.pi * 1.0 * t)        # 1 Hz = 60 BPM, genlik 5
    assert amplitude_at(values, FPS, bpm=60.0) == pytest.approx(5.0, rel=0.1)
    assert amplitude_at(values, FPS, bpm=180.0) < 0.5     # başka frekansta salınım yok


def test_amplitude_map_finds_the_swing_of_each_point():
    """Yalnız bir köşesi salınan videoda genlik haritası o köşeyi göstermeli."""
    t = np.arange(0, 10, 1 / FPS)
    frames = np.full((len(t), 40, 40), 120, np.float64)
    frames[:, :10, :10] += (8 * np.sin(2 * np.pi * 2.0 * t))[:, None, None]   # 2 Hz = 120 BPM
    harita = amplitude_map(np.clip(frames, 0, 255).astype(np.uint8), FPS, bpm=120.0)
    köşe = np.zeros(harita.shape, bool)
    köşe[: harita.shape[0] // 4, : harita.shape[1] // 4] = True
    assert np.median(harita[köşe]) > 5.0
    assert np.median(harita[~köşe]) < 1.0


def test_concentration_separates_one_spot_from_everywhere():
    """Tek noktada toplanan salınım 1'e, her yere yayılan salınım 0'a yakın değer verir."""
    toplu = np.full((40, 40), 0.1)
    toplu[18:22, 18:22] = 20.0
    assert concentration(toplu) > 0.9
    assert concentration(np.full((40, 40), 5.0)) == pytest.approx(0.05, abs=0.02)


def test_concentration_only_counts_the_bright_field():
    """Kadranın karanlık dışı hesaba katılmamalı."""
    harita = np.full((40, 40), 0.1)
    harita[:, :20] = 50.0                      # kadranın dışı: gürültülü ama sayılmayacak
    kadran = np.zeros((40, 40), bool)
    kadran[:, 20:] = True
    harita[10:14, 30:34] = 20.0                # kadranın içindeki gerçek kaynak
    assert concentration(harita, kadran) > 0.9


# ---------------------------------------------------------------------------
# Titreme tespiti
# ---------------------------------------------------------------------------

def test_detects_flicker_when_the_whole_image_pulses(heart_video):
    frames = _flickered(heart_video, freq_hz=3.0)
    frames, signal = _signal_of(heart_video, frames)
    found = detect_flicker(frames, signal, bpm=180.0)     # 3 Hz = 180 BPM
    assert isinstance(found, Flicker)
    assert found.freq_hz == pytest.approx(3.0, abs=0.1)
    assert found.concentration < config.HEART_FLICKER_MIN_CONCENTRATION


def test_a_real_heartbeat_is_not_flicker(heart_video):
    # Kalp yalnız kalp bölgesinde atar: dışarıdaki genlik içerdekinin yanında çok küçüktür.
    frames, signal = _signal_of(heart_video)
    bpm = estimate_bpm_fft(signal.signal, signal.fps)
    assert detect_flicker(frames, signal, bpm) is None


def test_the_heart_is_still_found_in_a_flickering_video(heart_video):
    # Titreme 3 Hz'de; kalp 63 BPM'de (1,05 Hz). Kalp hızı sorulduğunda titreme uyarısı verilmez.
    frames = _flickered(heart_video, freq_hz=3.0)
    frames, signal = _signal_of(heart_video, frames)
    assert detect_flicker(frames, signal, bpm=heart_video.bpm) is None


def test_the_body_moving_with_the_heart_is_not_flicker(heart_video):
    """Kalp attıkça hayvanın gövdesi de oynar; bu titreme DEĞİLDİR.

    Gerçek bir deney videosunda (Ethanol__0.5_Kalp-1-v2) tam bu yüzden yanlış alarm verildi:
    kalp 207 BPM'de düzgün atıyordu, gövde de onunla birlikte oynadığı için denetim "salınım her
    yerde" sandı. Ölçüldü: mikroskop çemberinde 0,129, doku kenarlarında 0,581, kalpte 1,727 —
    yani ne ışık titriyordu ne kamera oynuyordu.

    Ayırt edici nokta: ışık bütün kadranı AYNI anda etkiler, gövde hareketi ise yalnız hayvanın
    çevresinde kalır; kadranın geri kalanı sessizdir.
    """
    frames, signal = _signal_of(heart_video)
    frames = frames.astype(np.float64)
    t = np.asarray(signal.timestamps, dtype=float)
    dalga = np.sin(2 * np.pi * (heart_video.bpm / 60.0) * t)
    govde = np.zeros(frames.shape[1:], bool)                  # kalbin çevresindeki doku
    govde[:, : frames.shape[2] // 2] = True
    govde &= ~np.asarray(signal.roi_mask, bool)
    # Gövdenin salınımı kalbinkinin yaklaşık üçte biri: gerçek videoda ölçülen oran da buydu
    # (doku kenarlarında 0,581, kalpte 1,727). Eski yöntem bu videoda 0,192 oran verip yanlış
    # alarm veriyordu (eşik 0,15); yeni ölçütte enerji yine kalpte toplanıyor.
    frames[:, govde] += (1.0 * dalga)[:, None]
    frames = np.clip(frames, 0, 255).astype(np.uint8)
    assert detect_flicker(frames, signal, bpm=heart_video.bpm) is None


def test_flicker_is_still_caught_when_the_body_also_moves(heart_video):
    """Gövde oynasa BİLE ışık gerçekten titriyorsa uyarı yine verilmeli (düzeltme körleştirmesin)."""
    frames, signal = _signal_of(heart_video)
    frames = frames.astype(np.float64)
    t = np.asarray(signal.timestamps, dtype=float)
    dalga = np.sin(2 * np.pi * 3.0 * t)
    govde = np.zeros(frames.shape[1:], bool)
    govde[:, : frames.shape[2] // 2] = True
    govde &= ~np.asarray(signal.roi_mask, bool)
    frames[:, govde] += (1.0 * dalga)[:, None]                # gövde hareketi
    frames += (6.0 * dalga)[:, None, None]                    # ÜSTÜNE gerçek ışık titremesi
    frames = np.clip(frames, 0, 255).astype(np.uint8)
    assert isinstance(detect_flicker(frames, signal, bpm=180.0), Flicker)


def test_no_flicker_check_without_a_usable_bpm(heart_video):
    frames, signal = _signal_of(heart_video)
    assert detect_flicker(frames, signal, bpm=float("nan")) is None


# ---------------------------------------------------------------------------
# Kullanıcıya gösterilen uyarı
# ---------------------------------------------------------------------------

def test_warning_explains_the_flicker():
    warning = flicker_warning(Flicker(freq_hz=9.0, concentration=0.18), bpm=540.0)
    assert warning is not None and warning.code == "illumination_flicker"
    # Görüntünün tamamının salınmasının iki sebebi var: titreyen ışık ya da oynayan kamera.
    # Mesaj yalnız ışığı suçlarsa kullanıcı kamera hareketini aramaz (gerçek bir videoda oldu).
    assert "kamera" in warning.message.lower()
    assert "ışık" in warning.message.lower()
    assert warning.severity is Severity.ERROR
    assert "titre" in warning.message.lower() and "540" in warning.message


def test_no_warning_without_flicker():
    assert flicker_warning(None, bpm=180.0) is None
