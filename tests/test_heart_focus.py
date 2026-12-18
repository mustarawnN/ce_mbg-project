# Odak (netlik) ağırlığı: ısı haritası görüntünün ODAK DIŞI yerlerindeki salınıma aldanmamalı.
#
# Gerçek bir deney videosunda (Ethanol_%2.0_Kalp.MOV) program kalbi değil, kadranın sol üstündeki
# bulanık kütleyi seçti ve 123,5 BPM dedi; kullanıcının elle çizdiği gerçek kalp 174 BPM veriyordu.
# Çözüm: seçilen bölge "karenin yüzde kaçından daha net?" diye sınanır; eşiğin altındaysa kalp diye
# sunulmaz, kullanıcıdan elle işaretlemesi istenir (yanlış yer göstermektense sormak yeğdir).
#
# Eşik 20 gerçek videoda ölçülerek seçildi (config.HEART_FOCUS_MIN_RANK = %45):
#   - kalbin doğru bulunduğu 14 referans video: %49-71  -> hepsi kabul (gerileme yok)
#   - ışık titremesiyle bozulmuş 5 referans video: %17-40 -> red (zaten 540 BPM saçmalıyorlardı)
#   - kalbin bulanık yerde bulunduğu deney videosu: %43  -> red (eskiden 123,5 BPM diyordu)
# Oyları netlikle ağırlıklandırmayı da denedik; aynı videoda bölgeyi net ama yine yanlış bir yere
# taşıyıp denetimi atlattığı için vazgeçildi.
# Sorumlu: Vahit

import cv2
import numpy as np
import pytest

from daphniavision.heart.focus import focus_rank, sharpness_map
from daphniavision.heart.heatmap import compute_heatmap
from daphniavision.heart.roi import auto_roi

FPS, N, H, W = 30.0, 300, 240, 320
HEART = (slice(150, 180), slice(130, 160))     # küçük, NET kalp (3 Hz = 180 BPM)
BLUR = (slice(10, 130), slice(10, 130))        # geniş, ODAK DIŞI bozucu (2 Hz = 120 BPM)


def _video(heart_amp=12.0, blur_amp=30.0, noise=2.0, seed=0):
    """Net bir kalp ve onu bastıracak kadar geniş/güçlü, odak dışı bir bozucu içeren yapay video.

    Bozucu gerçektekine benzetilir: dokusuz (bulanık) bir kütle, kenarları yumuşak geçen,
    kalpten daha güçlü salınan. Kareye zamansal gürültü de eklenir (gerçek kamera gibi).
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(120, 18, (H, W)).astype(np.float32)          # her yer ince dokulu = net
    alpha = np.zeros((H, W), np.float32)
    alpha[BLUR] = 1.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), 10)                    # yumuşak geçiş
    smooth = np.full((H, W), 130, np.float32) + np.linspace(-6, 6, W)[None, :]
    base = base * (1 - alpha) + smooth * alpha                     # bozucu bölgede doku yok

    t = np.arange(N) / FPS
    frames = np.repeat(base[None], N, axis=0) + rng.normal(0, noise, (N, H, W)).astype(np.float32)
    frames[:, HEART[0], HEART[1]] += (heart_amp * np.sin(2 * np.pi * 3.0 * t))[:, None, None]
    frames += (blur_amp * np.sin(2 * np.pi * 2.0 * t))[:, None, None] * (alpha ** 3)[None]
    return np.clip(frames, 0, 255).astype(np.uint8)


def _center(mask):
    ys, xs = np.nonzero(mask)
    return ys.mean(), xs.mean()


def _on_the_heart(mask):
    y, x = _center(mask)
    return HEART[0].start <= y <= HEART[0].stop and HEART[1].start <= x <= HEART[1].stop


# ---------------------------------------------------------------------------
# Netlik ölçüsü — heart/focus.py
# ---------------------------------------------------------------------------

def test_sharpness_is_higher_where_the_image_is_sharp():
    s = sharpness_map(_video().mean(axis=0))
    assert s.shape == (H, W) and s.min() >= 0
    assert np.median(s[HEART]) > 5 * np.median(s[BLUR])


def test_focus_rank_places_a_sharp_region_above_a_blurred_one():
    s = sharpness_map(_video().mean(axis=0))
    net = np.zeros((H, W), bool); net[HEART] = True
    bulanik = np.zeros((H, W), bool); bulanik[BLUR] = True
    assert focus_rank(s, net) > 0.6                  # net bölge, karenin çoğundan daha net
    assert focus_rank(s, bulanik) < 0.2              # bulanık bölge en alt sıralarda


def test_focus_rank_of_an_empty_region_is_zero():
    assert focus_rank(np.ones((H, W), np.float32), np.zeros((H, W), bool)) == 0.0


def test_sharpness_needs_a_two_dimensional_frame():
    with pytest.raises(ValueError, match="2 boyutlu"):
        sharpness_map(np.zeros((4, 4, 3), np.float32))


def test_focus_rank_checks_the_sizes():
    with pytest.raises(ValueError, match="boyut"):
        focus_rank(np.ones((4, 4), np.float32), np.ones((5, 5), bool))


# ---------------------------------------------------------------------------
# Odak denetimi — heart/roi.py
# ---------------------------------------------------------------------------

def _heatmap_with_one_blob():
    heat = np.zeros((H, W), np.float32)
    heat[BLUR] = 1.0
    return heat


def test_auto_roi_refuses_an_out_of_focus_region():
    """Bulanık bir bölge kalp diye sunulmaz: None döner ve kullanıcıdan elle çizim istenir."""
    sharp = np.ones((H, W), np.float32)
    sharp[BLUR] = 0.0                                   # bölge karenin en bulanık yeri
    assert auto_roi(_heatmap_with_one_blob(), sharpness=sharp) is None


def test_auto_roi_accepts_a_sharp_region():
    sharp = np.zeros((H, W), np.float32)
    sharp[BLUR] = 1.0                                   # bölge karenin en net yeri
    assert auto_roi(_heatmap_with_one_blob(), sharpness=sharp) is not None


def test_auto_roi_without_a_focus_map_behaves_as_before():
    assert auto_roi(_heatmap_with_one_blob()) is not None


def test_auto_roi_checks_the_focus_map_size():
    with pytest.raises(ValueError, match="boyut"):
        auto_roi(_heatmap_with_one_blob(), sharpness=np.ones((5, 5), np.float32))


def test_the_blurred_region_would_be_chosen_without_the_check():
    """Hatanın kendisi: odak denetimi olmadan program bulanık bozucuyu kalp sanıyor."""
    frames = _video()
    mask = auto_roi(compute_heatmap(frames, FPS, downscale=4).values)
    assert mask is not None and not _on_the_heart(mask)


def test_the_blurred_region_is_refused_with_the_check():
    frames = _video()
    mask = auto_roi(compute_heatmap(frames, FPS, downscale=4).values,
                    sharpness=sharpness_map(frames.mean(axis=0)))
    assert mask is None


# ---------------------------------------------------------------------------
# Uçtan uca — kalp hattı
# ---------------------------------------------------------------------------

def test_the_heart_line_asks_instead_of_reporting_a_blurred_region():
    """Uçtan uca: odak dışı bir kütle kalbi bastırıyorsa hat sayı uydurmaz, elle çizim ister."""
    from daphniavision.heart.signal_extract import RoiNotFoundError, extract_heart_signal
    from daphniavision.schemas import PreprocessedVideo
    video = PreprocessedVideo(frames=_video(), fps=FPS, timestamps=np.arange(N) / FPS,
                              original_size=(W, H), scale=1.0)
    with pytest.raises(RoiNotFoundError, match="elle"):
        extract_heart_signal(video)


def test_a_clean_video_is_still_measured_automatically(heart_video):
    """Odak denetimi sağlam videolarda hiçbir şeyi bozmamalı: kalp yine otomatik bulunur."""
    from daphniavision.analysis.heart_analysis import analyze_heart_signal
    from daphniavision.heart.signal_extract import extract_heart_signal
    from daphniavision.schemas import PreprocessedVideo
    video = PreprocessedVideo(frames=heart_video.frames, fps=heart_video.fps,
                              timestamps=np.arange(len(heart_video.frames)) / heart_video.fps,
                              original_size=heart_video.frames.shape[1:][::-1], scale=1.0)
    signal = extract_heart_signal(video)
    assert signal.roi_source == "auto"
    assert analyze_heart_signal(signal).bpm == pytest.approx(heart_video.bpm, abs=5)
