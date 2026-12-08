"""Testler için sentetik (yapay) veri üreteçleri.

Neden yapay veri?
    Gerçek videoda doğru BPM'i kesin olarak bilmeyiz; elle sayım da hata içerir.
    Yapay veride cevabı biz belirleriz ("63 BPM verdim"), kodun bunu bulup bulmadığını kontrol ederiz.

Bu dosyadaki fonksiyonlar sade Python fonksiyonlarıdır; conftest.py bunları pytest fixture'ı
olarak testlere sunar. Ayrı dosyada durmalarının nedeni: hem testlerden hem notebook'lardan
hem de ileride sentetik video üretecinden doğrudan import edilebilmeleri.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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

    # 5) Atlanan atımın çevresindeki tek döngüyü sustur (genlik 0'a iner).
    if skipped_beats:
        gain = np.ones(n_frames)
        for k in skipped:
            near = np.abs(timestamps - ticks[k]) < 0.5 * mean_ibi
            gain[near] = 0.0
        beat_wave *= gain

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
