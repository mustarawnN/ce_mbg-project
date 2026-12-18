# Kalp bölgesinin (ROI) seçimi (yol haritası 4.3).
# Isı haritasından kalp maskesini otomatik çıkarır (eşikleme, morfolojik temizlik, en büyük bileşen).
# Seçilen bölge ODAK DIŞI ise kabul edilmez: kalp dokusu daima odaktadır, bulanık bir kütlenin
# salınımı kalp değildir (bkz. heart/focus.py). Böyle bir durumda None döner ve kullanıcıdan
# kalbi elle işaretlemesi istenir — yanlış yer göstermektense sormak yeğdir.
# Otomatik seçim başarısız olursa kullanıcının sitede çizdiği daire/çokgenden maske üretir.
# Sorumlu: Mustafa (odak denetimini Vahit ekledi)

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from daphniavision import config
from daphniavision.heart.focus import focus_rank

# Yumuşatılmış ısı haritasının en yüksek değeri bunun altındaysa "kalp bulunamadı" denir.
# Deneme: kalp olan sentetik videolarda tepe 0,34-0,83 (titreşimli olanlar en düşük), kalpsiz yalnız
# gürültülü videolarda 0,01-0,03. Gerçek videolarla (Aşama 5) gözden geçirilecek.
AUTO_ROI_MIN_PEAK = 0.2


def auto_roi(
    heatmap: np.ndarray,
    min_peak: float = AUTO_ROI_MIN_PEAK,
    sharpness: np.ndarray | None = None,
    min_rank: float = config.HEART_FOCUS_MIN_RANK,
) -> np.ndarray | None:
    """Isı haritasından kalp maskesini çıkarır.

    Önerilen adımlar:
      1. Haritayı hafifçe yumuşat (cv2.GaussianBlur, sigma ~2 piksel): tek tük gürültülü pikseller elensin.
      2. Tepe min_peak'in altındaysa None döndür (kalp görünmüyor -> sitede elle çizim istenir).
      3. Eşikle: tepenin yarısından (0,5 * max) yüksek pikseller.
      4. Morfolojik açma + kapama (scipy.ndimage.binary_opening / binary_closing): kırıntıları sil,
         delikleri kapat.
      5. Bağlı bileşenler (scipy.ndimage.label) arasından EN BÜYÜĞÜNÜ al: tek bir kalp maskesi.
      6. sharpness verilmişse: bulunan bölge karenin min_rank'inden daha net değilse None döndür
         (odak dışı bölge kalp olamaz; kullanıcıdan elle işaretlemesi istenir).

    sharpness: heart/focus.py'nin sharpness_map() çıktısı (haritayla aynı boyutta). Verilmezse
    odak denetimi yapılmaz ve davranış eskisi gibi olur.

    Döndürür: (H, W) bool maske (tek parça) veya None.
    """
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2:
        raise ValueError(f"heatmap 2 boyutlu olmalı, boyutu {heatmap.shape}")

    # 1. Yumuşat: tek tük parlayan gürültü pikselleri bölge oluşturmasın.
    smooth = cv2.GaussianBlur(heatmap, (0, 0), 2)
    peak = float(smooth.max())
    # 2. Tepe zayıfsa kalp görünmüyor demektir; sahte bölge uydurmak yerine elle çizim istenir.
    if peak < min_peak:
        return None

    # 3-4. Tepenin yarısından parlak pikseller; kırıntıları sil, delikleri kapat.
    mask = smooth >= 0.5 * peak
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_closing(mask, iterations=2)

    # 5. En büyük bağlı parça = kalp.
    labels, n_parts = ndimage.label(mask)
    if n_parts == 0:
        return None
    sizes = ndimage.sum(mask, labels, index=range(1, n_parts + 1))
    best = labels == (1 + int(np.argmax(sizes)))

    # 6. Odak denetimi: bulanık bir bölge kalp olamaz; emin olamıyorsak elle çizim isteriz.
    if sharpness is not None:
        if np.shape(sharpness) != best.shape:
            raise ValueError(
                f"Netlik haritasının boyutu {np.shape(sharpness)}, ısı haritasınınki {best.shape}."
            )
        if focus_rank(sharpness, best) < min_rank:
            return None
    return best


def circle_roi(shape: tuple[int, int], center: tuple[float, float], radius: float) -> np.ndarray:
    """Kullanıcının sitede çizdiği daireden maske üretir.

    shape: (yükseklik, genişlik); center: (x, y) piksel; radius: piksel.
    Daire görüntünün kenarından taşarsa taşan kısım kırpılır (hata değil).
    Hatalar: radius <= 0 veya maske tamamen görüntü dışında kalırsa ValueError.
    """
    if radius <= 0:
        raise ValueError(f"Dairenin yarıçapı pozitif olmalı, verilen: {radius}")
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2
    if not mask.any():
        raise ValueError("Çizilen daire tamamen görüntünün dışında.")
    return mask


def polygon_roi(shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
    """Kullanıcının sitede çizdiği çokgenden maske üretir (cv2.fillPoly; kenar pikselleri dahil).

    points: (N, 2) dizisi, her satır (x, y) piksel.
    Hatalar: 3'ten az nokta verilirse veya maske boşsa (çokgen tamamen görüntü dışında) ValueError.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Çokgen en az 3 noktadan oluşmalı; her nokta (x, y).")
    canvas = np.zeros(shape, np.uint8)
    cv2.fillPoly(canvas, [np.round(points).astype(np.int32)], 1)
    mask = canvas.astype(bool)
    if not mask.any():
        raise ValueError("Çizilen çokgen tamamen görüntünün dışında.")
    return mask
