# Kalp ısı haritası (yol haritası 4.2).
# Her pikselin zaman içindeki parlaklığına FFT uygulanır; kalp frekansında en çok enerji taşıyan
# bölge kalp olarak öne çıkar.
# Bağırsak hareketi ve bacak çırpması farklı frekanslarda olduğu için ayrışır.
# Sorumlu: Mustafa

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import detrend

from daphniavision import config


@dataclass
class Heatmap:
    """Isı haritası ve haritanın dayandığı kalp frekansı."""

    values: np.ndarray            # (yükseklik, genişlik) float32, 0-1; kare çözünürlüğünde
    freq_hz: float                # görüntünün genelinde baskın kalp frekansı (BPM = freq_hz * 60)


def compute_heatmap(
    frames: np.ndarray,
    fps: float,
    band_hz: tuple[float, float] = config.HEART_SEARCH_BAND_HZ,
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
         SINIR: Odak dışı geniş bir kütle kalpten güçlü salınıyorsa oylamayı O kazanır ve kalbin
         frekansı hiç aranmaz (gerçek bir videoda oldu: 174 BPM'lik kalp yerine 123,5 BPM).
         Oyları netlikle ağırlıklandırmayı denedik; aynı videoda bölgeyi net ama yine yanlış bir
         yere taşıdığı için VAZGEÇİLDİ. Bunun yerine seçilen bölge roi.py'de odak denetiminden
         geçer: bulanıksa kalp diye sunulmaz, kullanıcıdan elle işaretlemesi istenir.
      6. Harita = her pikselde f0 ± 1,5 kutu ve 2*f0 ± 1,5 kutudaki Pn toplamı (ikinci harmonik
         de kalbe ait). Sonuç 0-1 arası kalır.
      7. downscale > 1 ise harita kare çözünürlüğüne geri büyütülür (cv2.resize, INTER_LINEAR);
         böylece ROI maskesi doğrudan karelere uygulanabilir.

    Sınırlama: Görüntü titremesi büyükse (> ~1 piksel) arka plan dokusu da titrer ve harita zayıflar;
    sabitleme Ali'nin ön işlemesinde yapılır (preprocessing/stabilize.py).

    Döndürür: Heatmap(values (H, W) 0-1, freq_hz).
    Hatalar: frames 3 boyutlu değilse, fps / downscale geçersizse veya kayıt bandı çözecek kadar
    uzun değilse ValueError.
    """
    frames = np.asarray(frames)
    if frames.ndim != 3:
        raise ValueError(f"frames (kare, yükseklik, genişlik) olmalı, boyutu {frames.shape}")
    if fps <= 0:
        raise ValueError(f"fps pozitif olmalı, verilen: {fps}")
    if downscale < 1:
        raise ValueError(f"downscale en az 1 olmalı, verilen: {downscale}")
    n, h, w = frames.shape

    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    in_band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if in_band.sum() < 2:
        raise ValueError(
            f"Kayıt ısı haritası için çok kısa ({n} kare): {band_hz[0]}-{band_hz[1]} Hz bandında "
            "en az 2 frekans kutusu gerekir."
        )

    # 1. Küçült (bellek ve hız). En az 1 piksel kalsın.
    if downscale > 1:
        size = (max(1, w // downscale), max(1, h // downscale))
        frames = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])

    # 2. Her pikselden doğrusal eğilimi (ışık kayması) çıkar.
    x = detrend(frames.astype(np.float32), axis=0)

    # 3. Zaman ekseninde FFT -> piksel başına güç spektrumu.
    power = np.abs(np.fft.rfft(x, axis=0)).astype(np.float32) ** 2

    # 4. 0 Hz hariç TÜM frekansların toplam gücüne oranla (neden: yukarıdaki 4. madde).
    total = power[1:].sum(axis=0) + 1e-12
    band_power = power[in_band] / total
    band_freqs = freqs[in_band]

    # 5. Baskın frekans: bütün piksellerin "oyu" (bant içi oranların piksel ortalaması).
    f0 = float(band_freqs[int(np.argmax(band_power.mean(axis=(1, 2))))])

    # 6. f0 ve ikinci harmoniği (2*f0) çevresindeki güç payı.
    tol = 1.5 * (band_freqs[1] - band_freqs[0])
    near = (np.abs(band_freqs - f0) <= tol) | (np.abs(band_freqs - 2 * f0) <= tol)
    values = np.clip(band_power[near].sum(axis=0), 0.0, 1.0).astype(np.float32)

    # 7. Kare çözünürlüğüne geri büyüt; ROI maskesi doğrudan karelere uygulanabilsin.
    if values.shape != (h, w):
        values = np.clip(cv2.resize(values, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

    return Heatmap(values=values, freq_hz=f0)
