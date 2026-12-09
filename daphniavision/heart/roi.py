# Kalp bölgesinin (ROI) seçimi (yol haritası 4.3).
# Isı haritasından kalp maskesini otomatik çıkarır (eşikleme, morfolojik temizlik, en büyük bileşen).
# Otomatik seçim başarısız olursa kullanıcının sitede çizdiği daire/çokgenden maske üretir.
# Sorumlu: Mustafa

from __future__ import annotations

import numpy as np

# Yumuşatılmış ısı haritasının en yüksek değeri bunun altındaysa "kalp bulunamadı" denir.
# Deneme: kalp olan sentetik videolarda tepe 0,34-0,83 (titreşimli olanlar en düşük), kalpsiz yalnız
# gürültülü videolarda 0,01-0,03. Gerçek videolarla (Aşama 5) gözden geçirilecek.
AUTO_ROI_MIN_PEAK = 0.2


def auto_roi(heatmap: np.ndarray, min_peak: float = AUTO_ROI_MIN_PEAK) -> np.ndarray | None:
    """Isı haritasından kalp maskesini çıkarır.

    Önerilen adımlar:
      1. Haritayı hafifçe yumuşat (cv2.GaussianBlur, sigma ~2 piksel): tek tük gürültülü pikseller elensin.
      2. Tepe min_peak'in altındaysa None döndür (kalp görünmüyor -> sitede elle çizim istenir).
      3. Eşikle: tepenin yarısından (0,5 * max) yüksek pikseller.
      4. Morfolojik açma + kapama (scipy.ndimage.binary_opening / binary_closing): kırıntıları sil,
         delikleri kapat.
      5. Bağlı bileşenler (scipy.ndimage.label) arasından EN BÜYÜĞÜNÜ al: tek bir kalp maskesi.

    Döndürür: (H, W) bool maske (tek parça) veya None.
    """
    raise NotImplementedError("heart.roi.auto_roi")


def circle_roi(shape: tuple[int, int], center: tuple[float, float], radius: float) -> np.ndarray:
    """Kullanıcının sitede çizdiği daireden maske üretir.

    shape: (yükseklik, genişlik); center: (x, y) piksel; radius: piksel.
    Daire görüntünün kenarından taşarsa taşan kısım kırpılır (hata değil).
    Hatalar: radius <= 0 veya maske tamamen görüntü dışında kalırsa ValueError.
    """
    raise NotImplementedError("heart.roi.circle_roi")


def polygon_roi(shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
    """Kullanıcının sitede çizdiği çokgenden maske üretir (cv2.fillPoly; kenar pikselleri dahil).

    points: (N, 2) dizisi, her satır (x, y) piksel.
    Hatalar: maske boşsa (çokgen tamamen görüntü dışında) ValueError.
    """
    raise NotImplementedError("heart.roi.polygon_roi")
