"""Testler için sentetik (yapay) veri üreteçleri.

Neden yapay veri?
    Gerçek videoda doğru BPM'i kesin olarak bilmeyiz; elle sayım da hata içerir.
    Yapay veride cevabı biz belirleriz ("63 BPM verdim"), kodun bunu bulup bulmadığını kontrol ederiz.

Bu dosyadaki fonksiyonlar sade Python fonksiyonlarıdır; conftest.py bunları pytest fixture'ı
olarak testlere sunar. Ayrı dosyada durmalarının nedeni: hem testlerden hem notebook'lardan
hem de sentetik video üretecinden doğrudan import edilebilmeleri.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from daphniavision.schemas import PreprocessedVideo


@dataclass
class SyntheticHeartSignal:
    """Yapay kalp sinyali ve onu üretirken kullandığımız "doğru cevaplar"."""

    values: np.ndarray        # (kare,) kalp bölgesinin parlaklık sinyali
    timestamps: np.ndarray    # (kare,) saniye
    fps: float
    bpm: float                # kalbin iç ritmi (FFT tepesinin doğru cevabı); atlanan atım varsa
                              # sayılan atım biraz daha az olur, bkz. beat_times
    beat_times: np.ndarray    # (atım,) her atımın gerçek zamanı, saniye (doğru cevap)
    pause_times: np.ndarray   # (duraksama,) atlanan atımın olması gereken zamanlar

    @property
    def beat_count(self) -> int:
        return len(self.beat_times)

    @property
    def freq_hz(self) -> float:
        return self.bpm / 60.0


def make_heart_signal(
    bpm: float = 63.0,
    fps: float = 30.0,
    n_frames: int = 2000,
    harmonic: float = 0.35,
    noise_std: float = 0.3,
    drift: float = 1.0,
    body_motion: float = 0.0,
    ibi_cv: float = 0.0,
    skipped_beats: int = 0,
    seed: int = 0,
) -> SyntheticHeartSignal:
    """Bilinen BPM'li yapay bir kalp parlaklık sinyali üretir.

    Varsayılanlar referans videolara göre seçildi: 30 FPS, 2000 kare (~66,7 sn), ~63 BPM.

    Parametreler:
        bpm:          ortalama kalp atım hızı
        fps:          kare hızı
        n_frames:     kare sayısı
        harmonic:     2. harmoniğin genliği (temel bileşen = 1). Gerçek kalp sinyali saf sinüs değildir;
                      referans videonun spektrumunda 2. harmonik açıkça görülüyor.
        noise_std:    beyaz gürültünün standart sapması (kamera gürültüsü)
        drift:        yavaş parlaklık kaymasının genliği (ışık/odak değişimi)
        body_motion:  ~0,2 Hz'lik yavaş dalganın genliği (vücut kayması, RSK-02)
        ibi_cv:       atımlar arası sürenin değişkenlik katsayısı (0 = metronom gibi düzenli)
        skipped_beats: kaç atım atlansın (duraksama). Atlanan atımın yerinde iki katı uzun bir aralık olur.
        seed:         rastgele sayı tohumu; aynı tohum hep aynı sinyali üretir (tekrarlanabilir testler)
    """
    rng = np.random.default_rng(seed)
    timestamps = np.arange(n_frames) / fps
    duration = n_frames / fps
    mean_ibi = 60.0 / bpm                                   # ortalama atım aralığı (s)

    # 1) Atım zamanları: önce atımlar arası süreleri (IBI) üret, sonra toplayarak zamanları bul.
    #    İlk tik 0'dan önce başlıyor ve tikler videonun sonundan taşıyor; böylece videonun
    #    başında ve sonunda sinyal düz kalmıyor (ara değerleme her karede iki tik arasında).
    n_ibi = int(np.ceil(duration / mean_ibi)) + 5
    ibis = mean_ibi * (1.0 + ibi_cv * rng.standard_normal(n_ibi))
    ibis = np.clip(ibis, 0.3 * mean_ibi, None)              # negatif / sıfır aralık olmasın
    ticks = -rng.uniform(0, mean_ibi) + np.concatenate([[0.0], np.cumsum(ibis)])

    # 2) Atlanan atımlar: rastgele seçilen "tik"ler atım olmaktan çıkarılır.
    #    Faz yine bu tiklere göre ilerler (kalbin iç saati durmaz), ama o tikte kasılma olmaz.
    inside = np.flatnonzero((ticks > mean_ibi) & (ticks < duration - mean_ibi))
    skipped = rng.choice(inside, size=skipped_beats, replace=False) if skipped_beats else np.array([], int)

    # 3) Faz: her tikte faz 2π artar. Zaman ekseninde ara değerleme ile her karenin fazını bul.
    phase = 2 * np.pi * np.interp(timestamps, ticks, np.arange(len(ticks)))

    # 4) Dalga biçimi: temel bileşen + 2. harmonik. Fazı -π/2 kaydırıyoruz ki
    #    her tikte sinyal tepe yapsın (tepe = atım anı). Tepe 1 olacak şekilde ölçekleniyor.
    beat_wave = np.cos(phase) + harmonic * np.cos(2 * phase)
    beat_wave /= 1.0 + harmonic

    # 5) Atlanan atım: o döngü boyunca kalp gevşek (dinlenme hâlinde) kalır; sinyal dalganın
    #    DİP seviyesinde durur. (İlk sürümde 0'a, yani orta seviyeye çekiliyordu; bu gerçekçi değildi
    #    ve gürültüyle birleşip sahte tepeler üretiyordu.)
    if skipped_beats:
        rest_level = beat_wave.min()
        for k in skipped:
            near = np.abs(timestamps - ticks[k]) < 0.5 * mean_ibi
            beat_wave[near] = rest_level

    # 6) Bozucu etkiler: yavaş kayma, vücut hareketi, beyaz gürültü.
    t_norm = timestamps / duration
    slow = drift * (t_norm - 0.5 + 0.3 * np.sin(2 * np.pi * 0.05 * timestamps))
    motion = body_motion * np.sin(2 * np.pi * 0.2 * timestamps + rng.uniform(0, 2 * np.pi))
    noise = noise_std * rng.standard_normal(n_frames)
    values = beat_wave + slow + motion + noise

    beat_ticks = np.setdiff1d(np.arange(len(ticks)), skipped)
    beat_times = ticks[beat_ticks]
    beat_times = beat_times[(beat_times >= 0) & (beat_times < duration)]
    pause_times = np.sort(ticks[skipped])

    return SyntheticHeartSignal(
        values=values.astype(np.float64),
        timestamps=timestamps,
        fps=fps,
        bpm=bpm,
        beat_times=beat_times,
        pause_times=pause_times,
    )


# ---------------------------------------------------------------------------
# SENTETİK KALP VİDEOSU
# ---------------------------------------------------------------------------

@dataclass
class SyntheticHeartVideo:
    """Yapay mikroskop videosu ve doğru cevaplar (kalbin yeri, sinyali, bozucu nesnenin yeri)."""

    frames: np.ndarray            # (kare, yükseklik, genişlik) uint8, gri tonlu
    timestamps: np.ndarray        # (kare,) saniye
    fps: float
    signal: SyntheticHeartSignal  # kalbin parlaklığını belirleyen sinyal (BPM, atım zamanları)
    heart_mask: np.ndarray        # (yükseklik, genişlik) bool; kalbin dinlenme hâlindeki alanı
    heart_center: tuple[float, float]       # (x, y) piksel
    distractor_mask: np.ndarray   # (yükseklik, genişlik) bool; bozucu nesnenin hareket ettiği alan
    distractor_end_mask: np.ndarray  # yolun bir ucu: leke buraya her döngüde BİR kez gelir.
                                  # Bütün yolun ortalaması ise 2 kat frekansta titreşir (leke ortadan
                                  # her döngüde iki kez geçer); frekans ölçerken bu uç bölge kullanılır.
    distractor_freq_hz: float     # bozucu nesnenin hareket frekansı

    @property
    def bpm(self) -> float:
        return self.signal.bpm

    def to_preprocessed(self) -> PreprocessedVideo:
        """Ön işleme çıktısı gibi paketler; kalp kodu gerçek videoyla aynı girdiyi alsın diye.

        scale=1/8: sentetik video, referans videonun 1/8 küçültülmüş hâlini taklit eder;
        böylece kalp kodu (config.HEATMAP_DOWNSCALE // 8 = 1) kareleri tekrar küçültmez.
        """
        h, w = self.frames.shape[1:]
        return PreprocessedVideo(
            frames=self.frames, timestamps=self.timestamps, fps=self.fps, source_path="<sentetik>",
            original_size=(w * 8, h * 8), scale=1 / 8,
        )


def _tissue_background(rng: np.random.Generator, h: int, w: int, mean: float) -> np.ndarray:
    """Doku benzeri durağan arka plan: farklı ölçeklerde bulanıklaştırılmış gürültü + yumuşak eğim."""
    bg = np.zeros((h, w), np.float32)
    for sigma, amp in [(1.0, 4.0), (4.0, 8.0), (16.0, 14.0)]:
        layer = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
        bg += amp * layer / (layer.std() + 1e-6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    bg += 15.0 * ((xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle))
    return bg + mean


def make_heart_video(
    bpm: float = 63.0,
    fps: float = 30.0,
    n_frames: int = 600,
    size: tuple[int, int] = (128, 160),
    heart_axes: tuple[float, float] = (25.0, 18.0),
    heart_offset: float = 15.0,
    beat_amplitude: float = 2.0,
    size_pulse: float = 0.06,
    noise_std: float = 0.8,
    brightness_drift: float = 0.03,
    jitter_px: float = 0.0,
    distractor_freq_hz: float = 0.25,
    distractor_depth: float = 40.0,
    distractor_amplitude_px: float = 6.0,
    signal_kwargs: dict | None = None,
    seed: int = 0,
) -> SyntheticHeartVideo:
    """Gürültülü doku arka planında atan bir "kalp" ve hareket eden koyu bir "bozucu" içeren video üretir.

    Varsayılanlar 1. referans videonun 1/8 küçültülmüş hâline göre seçildi (160x128):
    arka plan ~115 gri, kalp ~15 gri daha parlak, kalp bölgesi parlaklığı atımla ~1,3 gri salınıyor,
    kamera gürültüsü ~0,8 gri. Testler hızlı çalışsın diye varsayılan 600 kare (20 sn).

    Parametreler:
        bpm, fps, n_frames: kalp hızı, kare hızı, kare sayısı
        size:               (yükseklik, genişlik) piksel
        heart_axes:         kalp elipsinin yarı eksenleri (piksel); yönü ve yeri rastgele
        heart_offset:       kalbin arka plana göre parlaklık farkı (gri seviyesi)
        beat_amplitude:     kalp içi parlaklığın atımla salınım genliği (gri seviyesi)
        size_pulse:         kalbin atımla büzülme oranı (0,06 = %6)
        noise_std:          her piksele her karede eklenen kamera gürültüsü
        brightness_drift:   ışığın video boyunca yavaşça değişme oranı (0,03 = %3)
        jitter_px:          bütün görüntünün yavaşça kayma genliği (piksel; vücut / lam kayması, RSK-02)
        distractor_*:       kalp dışında hareket eden koyu nesne (bağırsak gibi; frekansı 3-5 Hz
                            yapılırsa göz gibi). Isı haritasının kalbi bununla karıştırmaması test edilir.
        signal_kwargs:      make_heart_signal'a ek ayarlar (ör. {"skipped_beats": 2, "ibi_cv": 0.1}).
                            Videonun gürültüsü ayrıca eklendiği için sinyalin kendi gürültüsü varsayılan 0.
        seed:               aynı tohum aynı videoyu üretir
    """
    rng = np.random.default_rng(seed)
    h, w = size
    kw = {"noise_std": 0.0, "drift": 0.0, "body_motion": 0.0, "seed": seed}
    kw.update(signal_kwargs or {})
    sig = make_heart_signal(bpm=bpm, fps=fps, n_frames=n_frames, **kw)
    s = sig.values / (np.abs(sig.values).max() + 1e-9)       # -1..1 arası

    bg = _tissue_background(rng, h, w, mean=115.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Kalbin yeri ve yönü rastgele (referans videolarda da her seferinde farklı), kenarlardan uzak.
    a, b = heart_axes
    margin = a + 4
    cx, cy = rng.uniform(margin, w - margin), rng.uniform(margin, h - margin)
    theta = rng.uniform(0, np.pi)
    xr = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    yr = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
    radius = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)           # elips içinde < 1

    # Bozucu nesnenin yeri: kalpten uzak; bir doğru boyunca ileri-geri salınıyor.
    for _ in range(200):
        dx, dy = rng.uniform(15, w - 15), rng.uniform(15, h - 15)
        if np.hypot(dx - cx, dy - cy) > a + 6 + distractor_amplitude_px + 12:
            break
    d_angle = rng.uniform(0, 2 * np.pi)
    d_sigma = 5.0
    d_phase = rng.uniform(0, 2 * np.pi)

    timestamps = sig.timestamps
    frames = np.empty((n_frames, h, w), np.uint8)
    jitter_phase = rng.uniform(0, 2 * np.pi, size=2)
    for i, t in enumerate(timestamps):
        # Kalp: yumuşak kenarlı elips; atımda hem boyutu hem parlaklığı değişiyor.
        # İki etki aynı yönde: sinyal yükselince kalp hem büyür hem parlar. Ters yönde olsalardı
        # (büyürken kararsaydı) kalp bölgesinin ortalamasında birbirlerini kısmen götürürlerdi.
        scale = 1.0 + size_pulse * s[i]
        heart = 1.0 / (1.0 + np.exp((radius / scale - 1.0) / 0.08))
        frame = bg + heart * (heart_offset + beat_amplitude * s[i])

        # Bozucu: koyu Gauss leke.
        shift = distractor_amplitude_px * np.sin(2 * np.pi * distractor_freq_hz * t + d_phase)
        px, py = dx + shift * np.cos(d_angle), dy + shift * np.sin(d_angle)
        frame -= distractor_depth * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * d_sigma**2))

        # Işık kayması (çarpımsal) ve görüntü kayması.
        frame *= 1.0 + brightness_drift * (t / timestamps[-1] - 0.5)
        if jitter_px:
            jx = jitter_px * np.sin(2 * np.pi * 0.2 * t + jitter_phase[0])
            jy = jitter_px * np.sin(2 * np.pi * 0.13 * t + jitter_phase[1])
            frame = cv2.warpAffine(frame, np.float32([[1, 0, jx], [0, 1, jy]]), (w, h),
                                   borderMode=cv2.BORDER_REFLECT)

        frame += noise_std * rng.standard_normal((h, w)).astype(np.float32)
        frames[i] = np.clip(np.round(frame), 0, 255).astype(np.uint8)

    # Bozucunun izlediği bant: merkez çizgisi boyunca ±genlik, kalınlık ~2 sigma.
    proj = (xx - dx) * np.cos(d_angle) + (yy - dy) * np.sin(d_angle)
    perp = -(xx - dx) * np.sin(d_angle) + (yy - dy) * np.cos(d_angle)
    distractor_mask = (np.abs(proj) <= distractor_amplitude_px + d_sigma) & (np.abs(perp) <= 2 * d_sigma)
    distractor_end_mask = distractor_mask & (proj >= 0.5 * distractor_amplitude_px)

    return SyntheticHeartVideo(
        frames=frames,
        timestamps=timestamps,
        fps=fps,
        signal=sig,
        heart_mask=radius <= 1.0,
        heart_center=(float(cx), float(cy)),
        distractor_mask=distractor_mask,
        distractor_end_mask=distractor_end_mask,
        distractor_freq_hz=distractor_freq_hz,
    )
