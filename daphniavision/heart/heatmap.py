# Kalp ısı haritası (yol haritası 4.2).
# Her pikselin zaman içindeki parlaklığına FFT uygulanır; kalp frekansında en çok enerji taşıyan
# bölge kalp olarak öne çıkar.
# Bağırsak hareketi ve bacak çırpması farklı frekanslarda olduğu için ayrışır.
# Sorumlu: Mustafa

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daphniavision import config


@dataclass
class Heatmap:
    """Isı haritası ve haritanın dayandığı kalp frekansı."""

    values: np.ndarray            # (yükseklik, genişlik) float32, 0-1; kare çözünürlüğünde
    freq_hz: float                # görüntünün genelinde baskın kalp frekansı (BPM = freq_hz * 60)


def compute_heatmap(
    frames: np.ndarray,
    fps: float,
    band_hz: tuple[float, float] = config.HEART_BAND_HZ,
    downscale: int = 1,
) -> Heatmap:
    """Her pikselin "kalp frekansında atma" oranını hesaplar.

    Önerilen adımlar (deneme kodunda doğrulandı):
      1. downscale > 1 ise kareleri küçült (cv2.resize, INTER_AREA). Bellek: config.HEATMAP_DOWNSCALE.
      2. float32'ye çevir, her pikselin zaman serisinden doğrusal eğilimi çıkar
         (scipy.signal.detrend, axis=0): ışık kayması.
      3. Zaman ekseninde FFT (np.fft.rfft, axis=0) -> her piksel için güç spektrumu P(f).
      4. Normalleştir: Pn = P / (piksel başına 0 Hz HARİÇ TÜM frekansların toplam gücü).
         NEDEN tüm frekanslar, yalnız bant değil: Yavaş bozucu (bağırsak, ~0,25 Hz) ve görüntü titremesi
         gücünün çoğunu bandın ALTINDA taşır; yalnız banda göre oranlansaydı harmonikleri yüzünden
         kalp gibi parlardı. Toplam güce oranlayınca sönükleşir.
      5. Baskın frekans f0: Pn'nin bant içindeki kısmının bütün pikseller üzerinden ortalamasının tepesi.
         Kalp, bozuculardan geniş bir alan kapladığı için "oylamayı" kazanır. Gözün hızlı titremesi
         (3-5 Hz) bantta olsa bile alanı küçük olduğu için f0'ı ele geçiremez.
      6. Harita = her pikselde f0 ± 1,5 kutu ve 2*f0 ± 1,5 kutudaki Pn toplamı (ikinci harmonik
         de kalbe ait). Sonuç 0-1 arası kalır.
      7. downscale > 1 ise harita kare çözünürlüğüne geri büyütülür (cv2.resize, INTER_LINEAR);
         böylece ROI maskesi doğrudan karelere uygulanabilir.

    Sınırlama: Görüntü titremesi büyükse (> ~1 piksel) arka plan dokusu da titrer ve harita zayıflar;
    sabitleme Ali'nin ön işlemesinde yapılır (preprocessing/stabilize.py).

    Döndürür: Heatmap(values (H, W) 0-1, freq_hz).
    """
    raise NotImplementedError("heart.heatmap.compute_heatmap")
