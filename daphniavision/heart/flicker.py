# Işık titremesinin bulunması.
# Bazı kayıtlarda görüntünün TAMAMI düzenli olarak yanıp söner (şebeke frekansı, floresan lamba veya
# sıkıştırma). Titreme kalp bölgesinde de göründüğü için kalp atımı sanılabilir: referans videolarda
# (Kontrol 8, 19, 20) bu yüzden 540 BPM ölçülüyordu.
#
# ÖLÇÜT: salınım kadranda TOPLANMIŞ mı, DAĞINIK mı? (en güçlü %5 noktada enerjinin ne kadarı var?
# tamamen düzgün dağılmış bir haritada bu %5'tir, tek noktada toplanmışta 1'e yaklaşır.)
# Kalp küçük bir organdır: attığı frekanstaki salınımın enerjisi birkaç noktada toplanır. Işık
# titremesi ise kadranın her yerini aynı anda etkiler, enerji her yere yayılır.
# 22 gerçek videoda ölçüldü — enerjinin en güçlü %5 noktada toplanan kısmı:
#   titremeyle bozulmuş videolar : %16-24
#   kalbin gerçekten attığı videolar: %50-90
# Eşik ikisinin ortasına kondu (config.HEART_FLICKER_MIN_CONCENTRATION).
#
# NEDEN ESKİ YÖNTEM BIRAKILDI: Önce "kalbin dışındaki salınım içerdekine yakın mı?" diye bakılıyordu.
# Ama kalp attıkça hayvanın GÖVDESİ de oynar, üstelik video sıkıştırması kalbin ritmini bütün kareye
# zayıfça yayar. Gerçek bir videoda (Ethanol__0.5_Kalp-1-v2) kalp 207 BPM'de düzgün atarken bu yüzden
# yanlış alarm verildi. Ölçümler kameranın oynamadığını gösterdi (mikroskop çemberinde salınım 0,129,
# kalpte 1,727), ama dış/iç oranı yine de 0,41 çıkıyordu — gerçek titremelerdeki 0,46-0,49 ile
# neredeyse aynı. Blokların sessiz çeyreğine bakmak da ayırmadı. Toplanmışlık ikisini net ayırıyor.
# Sorumlu: Kalp hattı Mustafa'nın; bu kontrolü Vahit yazdı.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daphniavision import config
from daphniavision.analysis.filtering import clean_signal
from daphniavision.schemas import AnalysisWarning, HeartSignal, Severity

PIXEL_STRIDE = 4             # parlaklık ölçülürken her yönde kaç pikselde bir örnek alınır (hız için)
TOP_FRACTION = 0.05          # "en güçlü %5": enerjinin ne kadarının burada toplandığına bakılır
FIELD_MIN_BRIGHTNESS = 0.25  # kadranın ortanca parlaklığının bu kadarından karanlık yerler sayılmaz


@dataclass(frozen=True)
class Flicker:
    """Görüntünün tamamında görülen, kalp sanılan parlaklık salınımı."""

    freq_hz: float
    concentration: float     # enerjinin en güçlü %5 noktada toplanan kısmı (0'a yaklaştıkça ışık)

    @property
    def bpm(self) -> float:
        """Titremenin dakikadaki tekrar sayısı."""
        return self.freq_hz * 60.0


def amplitude_map(frames: np.ndarray, fps: float, bpm: float) -> np.ndarray:
    """Her nokta için verilen BPM'deki salınım genliği.

    Bütün spektrumu hesaplamak yerine yalnız o frekanstaki sinüs/kosinüs izdüşümü alınır; aranan
    tek bir frekans olduğu için bu hem yeterli hem çok daha hızlıdır. Hız için PIXEL_STRIDE kadar
    atlanarak örneklenir.
    """
    sample = frames[:, ::PIXEL_STRIDE, ::PIXEL_STRIDE].astype(np.float32)
    t = np.arange(len(sample), dtype=np.float32) / float(fps)
    window = np.hanning(len(sample)).astype(np.float32)
    açı = 2.0 * np.pi * (bpm / 60.0) * t
    merkezli = sample - sample.mean(axis=0)
    gerçek = np.tensordot(np.cos(açı) * window, merkezli, axes=(0, 0))
    sanal = np.tensordot(np.sin(açı) * window, merkezli, axes=(0, 0))
    return np.hypot(gerçek, sanal) / (window.sum() / 2)


def concentration(amplitudes: np.ndarray, field: np.ndarray | None = None) -> float:
    """Salınım enerjisinin ne kadarı en güçlü %5 noktada toplanmış? (0 = her yere yayılmış, 1 = tek nokta)

    field verilirse yalnız oradaki noktalar sayılır (mikroskop kadranının karanlık dışı elenir).
    Enerji genliğin karesidir; kare almak güçlü noktaları öne çıkarır, tam da aradığımız ayrım budur.
    """
    değerler = np.asarray(amplitudes, dtype=np.float64)
    değerler = değerler[np.asarray(field, bool)] if field is not None else değerler.ravel()
    if değerler.size < 20:
        return 1.0                                   # ölçecek kadar nokta yok: titreme deme
    enerji = değerler ** 2
    toplam = enerji.sum()
    if toplam <= 0:
        return 1.0
    # En güçlü %5 SIRALAMAYLA seçilir, değer eşiğiyle değil: harita tam düz olduğunda (tam da
    # titreme durumu) eşik bütün noktaları seçer ve ölçü tersine dönerdi.
    kaç = max(1, int(round(TOP_FRACTION * değerler.size)))
    return float(np.sort(enerji)[-kaç:].sum() / toplam)


def amplitude_at(values: np.ndarray, fps: float, bpm: float) -> float:
    """Sinyalin verilen BPM'deki salınım genliği (pencereli FFT ile)."""
    x = np.asarray(values, dtype=np.float64)
    if len(x) < 4 or bpm <= 0:
        return 0.0
    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft((x - x.mean()) * window)) / (window.sum() / 2)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fps)
    k = int(np.argmin(np.abs(freqs - bpm / 60.0)))
    # Tepe komşu kutuya kaymış olabilir (çözünürlük 1/süre); en yakın üç kutunun en büyüğü alınır.
    return float(spectrum[max(0, k - 1):k + 2].max())


def detect_flicker(
    frames: np.ndarray,
    signal: HeartSignal,
    bpm: float,
    min_concentration: float | None = None,
) -> Flicker | None:
    """Ölçülen kalp hızının aslında ışık titremesi olup olmadığına bakar.

    Ölçülen frekanstaki salınımın kadrandaki haritası çıkarılır. Enerji birkaç noktada toplanmışsa
    bu bir organdır (kalp); kadrana yayılmışsa ışıktır.

    Döndürür: titreme varsa Flicker, yoksa None.
    """
    limit = (
        config.HEART_FLICKER_MIN_CONCENTRATION if min_concentration is None else min_concentration
    )
    if not np.isfinite(bpm) or bpm <= 0 or len(frames) < 4:
        return None
    ortalama = frames[:, ::PIXEL_STRIDE, ::PIXEL_STRIDE].astype(np.float32).mean(axis=0)
    kadran = ortalama >= FIELD_MIN_BRIGHTNESS * float(np.median(ortalama))
    if kadran.sum() < 20:
        return None
    toplanma = concentration(amplitude_map(frames, signal.fps, bpm), kadran)
    if toplanma >= limit:
        return None
    return Flicker(freq_hz=bpm / 60.0, concentration=float(toplanma))


def flicker_warning(flicker: Flicker | None, bpm: float) -> AnalysisWarning | None:
    """Titreme bulunduysa kullanıcıya gösterilecek uyarı; yoksa None."""
    if flicker is None:
        return None
    return AnalysisWarning(
        "illumination_flicker",
        f"Ölçülen {bpm:.0f} BPM ({flicker.freq_hz:.1f} Hz) yalnız kalp bölgesinde değil, görüntünün "
        "tamamında görülüyor. Bunun iki sebebi olabilir: ışık titremesi (floresan lamba veya şebeke "
        "frekansı) ya da kaydın sırasında kameranın oynaması/yakınlaştırılması. Sonucu kullanmadan "
        "önce videoyu izleyin; kaydı sabit ışıkla ve kameraya hiç dokunmadan tekrarlamak en "
        "güvenlisidir.",
        Severity.ERROR,
    )
