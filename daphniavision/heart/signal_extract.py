# Kalp bölgesinden 1 boyutlu zaman sinyalinin çıkarılması (yol haritası 4.4).
# İki yöntem: ROI ortalama parlaklığı ve optik akış (Farneback, kalbin genişleyip daralması).
# Yöntemlerin sinyal/gürültü oranını (SNR) karşılaştırıp en temiz sinyali seçer.
# Görüntü tarafının giriş noktası extract_heart_signal'dır: PreprocessedVideo -> HeartSignal.
#
# Neden "kare farkı" yöntemi yok: İşaretli kare farkının ortalaması, ortalama parlaklığın türevidir;
# yeni bilgi taşımaz. Mutlak kare farkı ise frekansı İKİYE KATLAR (kasılma da gevşeme de fark üretir),
# BPM'i yanlış verir.
# Sorumlu: Mustafa

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from scipy.signal import detrend

from daphniavision import config
from daphniavision.heart.focus import sharpness_map
from daphniavision.heart.heatmap import compute_heatmap
from daphniavision.heart.roi import auto_roi
from daphniavision.schemas import HeartSignal, PreprocessedVideo

METHODS = ("mean_intensity", "optical_flow")

# Optik akış yalnız ROI'nin çevresindeki kesitte hesaplanır (tam karede 1280x1024 çok yavaş olurdu).
# Kesit, ROI'nin her yönünde boyutunun bu oranı kadar (en az FLOW_MIN_MARGIN_PX) genişletilir;
# kenara yakın akış güvenilmez olduğu için kalbin etrafında pay bırakılır.
FLOW_MARGIN_FRACTION = 0.25
FLOW_MIN_MARGIN_PX = 8

# Farneback ayarları (deneme kodunda sentetik ve referans videolarla seçildi):
# piramit ölçeği, piramit kat sayısı, pencere boyu, yineleme, komşuluk, Gauss sigması.
FARNEBACK_PARAMS = (0.5, 2, 9, 2, 5, 1.1, 0)


class RoiNotFoundError(RuntimeError):
    """Isı haritasında kalp bulunamadı. Site bu hatayı yakalayıp kullanıcıdan kalbi elle çizmesini ister.

    heatmap: hesaplanan ısı haritası (kullanıcıya elle çizim sırasında gösterilebilir) veya None.
    """

    def __init__(self, message: str, heatmap: np.ndarray | None = None) -> None:
        super().__init__(message)
        self.heatmap = heatmap


def mean_intensity(frames: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """Her karede ROI içindeki piksellerin ortalama parlaklığı.

    Döndürür: (kare,) float64 dizi.
    """
    roi_mask = _check_mask(roi_mask, frames.shape[1:])
    return frames[:, roi_mask].astype(np.float64).mean(axis=1)


def optical_flow_signal(
    frames: np.ndarray, roi_mask: np.ndarray, progress: Callable[[float], None] | None = None
) -> np.ndarray:
    """Kalbin genişleyip daralmasını optik akışla ölçer.

    Önerilen adımlar:
      1. Ardışık kare çiftleri arasında yoğun optik akış (cv2.calcOpticalFlowFarneback, uint8 kareler).
      2. ROI içindeki her pikselin akış vektörünü ROI merkezinden dışarı bakan birim vektöre izdüşür:
         pozitif = genişleme, negatif = daralma. ROI içinde ortalaması alınır.
      3. Bu, kareden kareye HIZDIR; kümülatif toplam (np.cumsum) kalbin "boyutunu" verir.
         İlk karenin değeri 0.
    Neden radyal bileşen: akış büyüklüğü (|v|) hem genişlemede hem daralmada pozitif olurdu ve
    frekans ikiye katlanırdı.

    progress: verilirse ilerleme (0-1) her ~50 karede bir bildirilir (en uzun adım budur).

    Döndürür: (kare,) float64 dizi. Yavaş kayma içerebilir; filtre sinyal tarafında uygulanır.
    """
    roi_mask = _check_mask(roi_mask, frames.shape[1:])
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)

    # Hesabı ROI çevresindeki kesitle sınırla.
    ys, xs = np.nonzero(roi_mask)
    h, w = roi_mask.shape
    margin_y = max(FLOW_MIN_MARGIN_PX, int(FLOW_MARGIN_FRACTION * (ys.max() - ys.min() + 1)))
    margin_x = max(FLOW_MIN_MARGIN_PX, int(FLOW_MARGIN_FRACTION * (xs.max() - xs.min() + 1)))
    y0, y1 = max(0, ys.min() - margin_y), min(h, ys.max() + margin_y + 1)
    x0, x1 = max(0, xs.min() - margin_x), min(w, xs.max() + margin_x + 1)
    crop = frames[:, y0:y1, x0:x1]
    ys, xs = ys - y0, xs - x0

    # ROI merkezinden dışarı bakan birim vektörler.
    dx, dy = xs - xs.mean(), ys - ys.mean()
    r = np.hypot(dx, dy) + 1e-6
    ux, uy = dx / r, dy / r

    radial_speed = np.zeros(len(frames))
    for i in range(1, len(frames)):
        flow = cv2.calcOpticalFlowFarneback(crop[i - 1], crop[i], None, *FARNEBACK_PARAMS)
        radial_speed[i] = (flow[ys, xs, 0] * ux + flow[ys, xs, 1] * uy).mean()
        if progress is not None and i % 50 == 0:
            progress(i / len(frames))
    return np.cumsum(radial_speed)


def signal_snr(
    values: np.ndarray, fps: float, band_hz: tuple[float, float] = config.HEART_SEARCH_BAND_HZ
) -> float:
    """Yöntem seçimi için kaba sinyal/gürültü oranı.

    Doğrusal eğilim çıkarıldıktan sonra bant içindeki güç spektrumunda: en güçlü tepe (± 1 kutu)
    gücü / bandın geri kalanının gücü. Temiz periyodik sinyalde büyük, gürültüde küçük.
    """
    x = detrend(np.asarray(values, dtype=np.float64))
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fps)
    band = power[(freqs >= band_hz[0]) & (freqs <= band_hz[1])]
    if len(band) < 3:
        return 0.0
    k = int(np.argmax(band))
    peak = band[max(0, k - 1):k + 2].sum()
    return float(peak / (band.sum() - peak + 1e-12))


def extract_heart_signal(
    video: PreprocessedVideo,
    roi_mask: np.ndarray | None = None,
    method: str = "auto",
    heatmap_downscale: int | None = None,
    progress: Callable[[float], None] | None = None,
) -> HeartSignal:
    """Görüntü tarafının giriş noktası: PreprocessedVideo -> HeartSignal.

    Adımlar:
      1. roi_mask verilmemişse: heatmap.compute_heatmap -> roi.auto_roi (roi_source="auto").
         auto_roi None döndürürse RoiNotFoundError fırlatılır.
         roi_mask verilmişse (kullanıcı çizdi): doğrudan kullanılır (roi_source="manual"), ısı haritası
         hesaplanmaz (heatmap=None).
      2. method: "mean_intensity" | "optical_flow" | "auto". "auto" iki yöntemi de hesaplayıp
         signal_snr'ı yüksek olanı seçer. Bilinmeyen yöntem -> ValueError.
      3. HeartSignal doldurulur: signal, timestamps, fps, roi_mask, method (seçilen yöntem),
         roi_source, heatmap (Heatmap.values), snr ve
         valid = ~video.quality.bad_frames (video.quality None ise None: tüm kareler geçerli sayılır).

    Sinyal her zaman video.frames'ten (CLAHE uygulanmamış kareler) çıkarılır; CLAHE parlaklığı
    kareden kareye değiştirebildiği için BPM ölçümünü bozabilir.

    heatmap_downscale: None ise config.HEATMAP_DOWNSCALE // round(1 / video.scale) (en az 1).
        config değeri tam çözünürlüğe (1280x1024) göre; kareler önceden küçültülmüşse tekrar küçültülmez.
    progress: verilirse ilerleme (0-1) bildirilir: ısı haritası ~%20, sinyaller %20-100.
    """
    report = progress or (lambda fraction: None)
    if method != "auto" and method not in METHODS:
        raise ValueError(f"Bilinmeyen yöntem: {method!r}. Seçenekler: auto, {', '.join(METHODS)}")
    frames = video.frames

    # 1. Kalp bölgesi: kullanıcının çizdiği ya da ısı haritasından otomatik.
    heatmap = None
    if roi_mask is not None:
        roi_mask = _check_mask(roi_mask, frames.shape[1:])
        roi_source = "manual"
    else:
        if heatmap_downscale is None:
            already = max(1, round(1.0 / video.scale))
            heatmap_downscale = max(1, config.HEATMAP_DOWNSCALE // already)
        heatmap = compute_heatmap(frames, video.fps, downscale=heatmap_downscale).values
        # Netlik haritası: odak dışı bir bölge kalp diye sunulmasın (heart/focus.py).
        roi_mask = auto_roi(heatmap, sharpness=sharpness_map(frames.mean(axis=0)))
        if roi_mask is None:
            raise RoiNotFoundError(
                "Videoda kalp otomatik bulunamadı. Lütfen kalbi görüntü üzerinde elle işaretleyin.",
                heatmap=heatmap,
            )
        roi_source = "auto"

    # 2. Sinyal: istenen yöntem ya da ("auto") SNR'ı yüksek olan.
    extractors = {"mean_intensity": mean_intensity, "optical_flow": optical_flow_signal}
    candidates = METHODS if method == "auto" else (method,)
    report(0.2)
    best_method, best_values, best_snr = None, None, -np.inf
    for name in candidates:
        if name == "optical_flow":
            # Optik akış yavaş; kalan ilerlemenin çoğu ona ayrılır.
            start = 0.25 if len(candidates) > 1 else 0.2
            values = optical_flow_signal(frames, roi_mask, lambda f, s=start: report(s + (1.0 - s) * f))
        else:
            values = extractors[name](frames, roi_mask)
        snr = signal_snr(values, video.fps)
        if snr > best_snr:
            best_method, best_values, best_snr = name, values, snr

    # 3. Paketle. Kalite bayrakları varsa sorunlu kareler "geçersiz" işaretlenir.
    valid = None if video.quality is None else ~video.quality.bad_frames
    report(1.0)
    return HeartSignal(
        signal=best_values,
        timestamps=video.timestamps,
        roi_mask=roi_mask,
        method=best_method,
        heatmap=heatmap,
        snr=float(best_snr),
        fps=video.fps,
        valid=valid,
        roi_source=roi_source,
    )


def _check_mask(roi_mask: np.ndarray, frame_shape: tuple[int, int]) -> np.ndarray:
    """ROI maskesinin kare boyutunda, bool ve boş olmadığını kontrol eder."""
    roi_mask = np.asarray(roi_mask)
    if roi_mask.shape != tuple(frame_shape):
        raise ValueError(f"ROI maskesi boyutu {roi_mask.shape}, kare boyutu {tuple(frame_shape)} olmalı")
    roi_mask = roi_mask.astype(bool, copy=False)
    if not roi_mask.any():
        raise ValueError("ROI maskesi boş: kalp bölgesi seçilmemiş")
    return roi_mask
