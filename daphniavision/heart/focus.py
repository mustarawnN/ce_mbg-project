# Netlik (odak) denetimi: ısı haritasının seçtiği bölge gerçekten ODAKTA mı?
#
# Neden gerekli: Isı haritası "en çok atan yeri" arar. Mikroskopta odak düzlemi dışında kalan
# kütleler (canlının üstünden geçen bulanık doku, kadranın kenarı) ışık kırılması yüzünden kalpten
# daha güçlü salınabilir. Gerçek bir deney videosunda tam bu oldu: program kalbi değil sol üstteki
# bulanık kütleyi seçti ve 123,5 BPM dedi; kullanıcının elle çizdiği gerçek kalp 174 BPM veriyordu.
# Kalp dokusu daima odaktadır: odak dışındaki salınım kalp değildir.
#
# Ölçü: Laplace süzgecinin yerel değişkenliği (variance of Laplacian) — netlik ölçmenin standart yolu.
# MUTLAK değil SIRALAMA kullanılır: "bu bölge, görüntünün yüzde kaçından daha net?" Mutlak değerler
# videodan videoya (aydınlatma, büyütme, sıkıştırma) çok değişiyor; 19 referans videoda mutlak eşik
# hepsini reddetmişti, sıralama ise sağlamları (en düşük %49) bozuklardan (en çok %40) ayırdı.
#
# Sınır: Bu denetim yanlış yeri ELEMEYİ sağlar, doğrusunu bulmayı değil. Elenince kullanıcıdan
# kalbi elle işaretlemesi istenir; Video Yükle sayfasındaki "Kalbi ben işaretleyeceğim" seçeneği
# ve sonuç sayfasındaki çizim aracı bunun içindir.
# Sorumlu: Vahit

from __future__ import annotations

import cv2
import numpy as np

from daphniavision import config


def sharpness_map(frame: np.ndarray, window: int = config.HEART_FOCUS_WINDOW) -> np.ndarray:
    """Karenin her noktası için yerel netlik (Laplace'ın kutu içindeki değişkenliği).

    window: netliğin ölçüldüğü kutu kenarı (piksel). Kalp gibi küçük bir organı tek başına
    değerlendirebilecek kadar küçük, gürültüye kapılmayacak kadar büyük olmalı.
    Değerler mutlak değildir; yalnız aynı kare içinde karşılaştırmak için anlamlıdır.
    """
    frame = np.asarray(frame, dtype=np.float32)
    if frame.ndim != 2:
        raise ValueError(f"frame 2 boyutlu olmalı, boyutu {frame.shape}")
    window = max(3, int(window) | 1)
    lap = cv2.Laplacian(frame, cv2.CV_32F, ksize=3)
    mean = cv2.boxFilter(lap, -1, (window, window))
    return np.maximum(cv2.boxFilter(lap * lap, -1, (window, window)) - mean * mean, 0.0)


def focus_rank(sharpness: np.ndarray, mask: np.ndarray) -> float:
    """Maskelenen bölge, görüntünün ne kadarından daha net? (0 = en bulanık, 1 = en net)

    Bölgenin netlik ORTANCASI, karedeki bütün noktaların netlikleri arasında sıralanır.
    Ortanca kullanılır: bölgenin içindeki tek tük keskin kenar sonucu şişirmesin.
    """
    sharpness = np.asarray(sharpness, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if sharpness.shape != mask.shape:
        raise ValueError(f"Netlik haritası {sharpness.shape}, maske {mask.shape}: boyutlar aynı olmalı.")
    if not mask.any():
        return 0.0
    return float((sharpness < np.median(sharpness[mask])).mean())
