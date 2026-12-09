# GEÇİCİ video okuyucu (yol haritası 4.1).
# Ali'nin preprocessing/video_io.py modülü hazır olana kadar kalp hattının gerçek videoları
# okuyabilmesi için. Videoyu gri tonlu kareler + gerçek zaman damgaları olarak PreprocessedVideo'ya çevirir.
# Ali'nin modülü gelince bu dosya silinir ve çağıran yerler video_io'ya yönlendirilir;
# çıktı aynı sözleşme (PreprocessedVideo) olduğu için kalp kodunun geri kalanı değişmez.
# Sorumlu: Mustafa

from __future__ import annotations

from pathlib import Path

import numpy as np

from daphniavision.schemas import PreprocessedVideo


def read_video(path: str | Path, downscale: int = 1, max_frames: int | None = None) -> PreprocessedVideo:
    """Videoyu okuyup gri tonlu kareler ve zaman damgalarıyla PreprocessedVideo döndürür.

    Parametreler:
        path:       video dosyası (.mp4, .avi ...)
        downscale:  kareler bu kat küçültülür (cv2.resize, INTER_AREA). Referans videolar 1280x1024;
                    küçültmeden 2000 kare ~2,6 GB (uint8) eder. Okurken küçültmek belleği korur.
                    Sonuçtaki PreprocessedVideo.scale = 1 / downscale olur; original_size orijinal
                    (genişlik, yükseklik) değerini taşır. quality None bırakılır (kalite kontrolü Ali'de).
        max_frames: en fazla bu kadar kare okunur (None = hepsi); testler ve hızlı önizleme için.

    Zaman damgaları: her kare için cv2.CAP_PROP_POS_MSEC okunur (RSK-03: değişken FPS'li videoda
    kare numarası / FPS yanlış olur). İlk kare 0 sn olacak şekilde kaydırılır. Okunan damgalar
    kesin artan değilse (bazı kodekler 0 döndürür) kare numarası / FPS kullanılır.

    Hatalar: dosya yoksa FileNotFoundError, açılamıyorsa veya hiç kare okunamıyorsa ValueError.
    """
    raise NotImplementedError("heart.video_reader.read_video")
