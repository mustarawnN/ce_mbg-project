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

import numpy as np

from daphniavision import config
from daphniavision.schemas import HeartSignal, PreprocessedVideo

METHODS = ("mean_intensity", "optical_flow")


class RoiNotFoundError(RuntimeError):
    """Isı haritasında kalp bulunamadı. Site bu hatayı yakalayıp kullanıcıdan kalbi elle çizmesini ister."""


def mean_intensity(frames: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """Her karede ROI içindeki piksellerin ortalama parlaklığı.

    Döndürür: (kare,) float64 dizi.
    """
    raise NotImplementedError("heart.signal_extract.mean_intensity")


def optical_flow_signal(frames: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """Kalbin genişleyip daralmasını optik akışla ölçer.

    Önerilen adımlar:
      1. Ardışık kare çiftleri arasında yoğun optik akış (cv2.calcOpticalFlowFarneback, uint8 kareler).
      2. ROI içindeki her pikselin akış vektörünü ROI merkezinden dışarı bakan birim vektöre izdüşür:
         pozitif = genişleme, negatif = daralma. ROI içinde ortalaması alınır.
      3. Bu, kareden kareye HIZDIR; kümülatif toplam (np.cumsum) kalbin "boyutunu" verir.
         İlk karenin değeri 0.
    Neden radyal bileşen: akış büyüklüğü (|v|) hem genişlemede hem daralmada pozitif olurdu ve
    frekans ikiye katlanırdı.

    Döndürür: (kare,) float64 dizi. Yavaş kayma içerebilir; filtre sinyal tarafında uygulanır.
    """
    raise NotImplementedError("heart.signal_extract.optical_flow_signal")


def signal_snr(
    values: np.ndarray, fps: float, band_hz: tuple[float, float] = config.HEART_BAND_HZ
) -> float:
    """Yöntem seçimi için kaba sinyal/gürültü oranı.

    Doğrusal eğilim çıkarıldıktan sonra bant içindeki güç spektrumunda: en güçlü tepe (± 1 kutu)
    gücü / bandın geri kalanının gücü. Temiz periyodik sinyalde büyük, gürültüde küçük.
    """
    raise NotImplementedError("heart.signal_extract.signal_snr")


def extract_heart_signal(
    video: PreprocessedVideo,
    roi_mask: np.ndarray | None = None,
    method: str = "auto",
    heatmap_downscale: int | None = None,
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
    """
    raise NotImplementedError("heart.signal_extract.extract_heart_signal")
