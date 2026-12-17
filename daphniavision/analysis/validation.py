# Yazılımın ölçtüğü kalp hızının, elle sayımla doğrulanması (T10 / REQ-04).
# MBG ekibi videoları yavaşlatıp kalp atımlarını elle sayar; bu modül iki ölçümü karşılaştırır:
# Pearson korelasyonu, ortalama mutlak hata (MAE), sapma (bias) ve Bland-Altman uyum sınırları.
# Komut satırı arayüzü scripts/validate.py içindedir; buradaki fonksiyonlar Streamlit'e ve dosya
# biçimine bağlı olmadığı için test edilebilir ve raporda da kullanılabilir.
# Sorumlu: Vahit

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from daphniavision import config

COLUMNS = ("video_id", "sayan_kisi", "baslangic_s", "bitis_s", "atim_sayisi")
DEFAULT_TOLERANCE_BPM = 10.0     # REQ-04: elle sayımla fark bu kadarın içinde olmalı
REQUIRED_PEARSON_R = 0.90        # REQ-04: en az bu korelasyon
REQUIRED_MAE_BPM = 10.0          # REQ-04: ortalama mutlak hata en çok bu kadar


@dataclass(frozen=True)
class ManualCount:
    """Elle sayım dosyasının bir satırı: bir kişinin bir videonun bir aralığında saydığı atımlar."""

    video_id: str
    counter: str
    start_s: float
    end_s: float
    beats: int
    note: str = ""

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def bpm(self) -> float:
        """Elle sayımdan dakikadaki atım sayısı."""
        return self.beats / self.duration_s * 60.0


@dataclass(frozen=True)
class Agreement:
    """İki ölçüm dizisinin (elle ve yazılım) uyumu."""

    n: int
    pearson_r: float | None
    mae: float
    bias: float                  # yazılım - elle (ortalama); pozitifse yazılım yüksek ölçüyor
    sd: float                    # farkların standart sapması
    loa_low: float               # Bland-Altman alt uyum sınırı (bias - 1,96 SD)
    loa_high: float              # Bland-Altman üst uyum sınırı (bias + 1,96 SD)
    within_tolerance: float      # toleransın içinde kalan ölçümlerin oranı (0-1)
    tolerance_bpm: float


def read_manual_counts(path: str | Path) -> list[ManualCount]:
    """Elle sayım CSV'sini okur (çekim rehberindeki biçim).

    Virgül veya noktalı virgülle ayrılmış, UTF-8 (Excel'in BOM'u dahil) dosyaları kabul eder.
    Hatalar: eksik sütun veya sıfır uzunlukta zaman aralığı -> ValueError.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    delimiter = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    headers = {(h or "").strip() for h in (reader.fieldnames or [])}
    missing = [c for c in COLUMNS if c not in headers]
    if missing:
        raise ValueError(f"Elle sayım dosyasında eksik sütun(lar): {', '.join(missing)}")

    rows: list[ManualCount] = []
    for line_no, raw in enumerate(reader, start=2):
        row = ManualCount(
            video_id=(raw["video_id"] or "").strip(),
            counter=(raw["sayan_kisi"] or "").strip(),
            start_s=float(raw["baslangic_s"]),
            end_s=float(raw["bitis_s"]),
            beats=int(float(raw["atim_sayisi"])),
            note=(raw.get("not") or "").strip(),
        )
        if row.duration_s <= 0:
            raise ValueError(f"{line_no}. satır: sayım süresi sıfır veya negatif "
                             f"({row.start_s} - {row.end_s} sn).")
        rows.append(row)
    return rows


def bpm_in_window(beat_times: np.ndarray, start_s: float, end_s: float) -> float | None:
    """Yazılımın bulduğu atımlardan, verilen zaman aralığındaki BPM. Aralıkta atım yoksa None.

    Sayan kişi videonun belirli bir aralığına baktığı için yazılımın da aynı aralığa bakması gerekir;
    kalp hızı video boyunca değişebilir.
    """
    # Aralık yarı açıktır [başlangıç, bitiş): tam sınıra düşen bir atım iki pencerede birden sayılmaz.
    times = np.asarray(beat_times, dtype=float)
    inside = times[(times >= start_s) & (times < end_s)]
    if len(inside) == 0 or end_s <= start_s:
        return None
    return len(inside) / (end_s - start_s) * 60.0


def software_bpm_for(
    row: ManualCount,
    beat_times: np.ndarray | None,
    whole_video_bpm: float | None,
) -> float | None:
    """Bir elle sayım satırına karşılık gelen yazılım sonucu.

    Atım zamanları varsa aynı zaman aralığından hesaplanır; yoksa videonun tamamının BPM'i kullanılır.
    """
    if beat_times is not None and len(np.asarray(beat_times)):
        windowed = bpm_in_window(beat_times, row.start_s, row.end_s)
        if windowed is not None:
            return windowed
    return whole_video_bpm


def agreement(
    manual: list[float],
    software: list[float],
    tolerance_bpm: float = DEFAULT_TOLERANCE_BPM,
) -> Agreement:
    """İki ölçüm dizisinin uyumu: Pearson r, MAE, sapma ve Bland-Altman sınırları [19].

    Hata: diziler farklı uzunluktaysa ValueError. İki ölçümden az varsa pearson_r None döner.
    """
    a, b = np.asarray(manual, dtype=float), np.asarray(software, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Elle ve yazılım ölçümlerinin sayısı eşit olmalı ({a.size} / {b.size}).")
    if a.size == 0:
        raise ValueError("Karşılaştırılacak ölçüm yok.")
    diff = b - a
    bias, sd = float(diff.mean()), float(diff.std(ddof=1)) if a.size > 1 else 0.0
    r = float(np.corrcoef(a, b)[0, 1]) if a.size > 1 and a.std() > 0 and b.std() > 0 else None
    if r is not None and math.isnan(r):
        r = None
    return Agreement(
        n=int(a.size),
        pearson_r=r,
        mae=float(np.abs(diff).mean()),
        bias=bias,
        sd=sd,
        loa_low=bias - 1.96 * sd,
        loa_high=bias + 1.96 * sd,
        within_tolerance=float((np.abs(diff) <= tolerance_bpm).mean()),
        tolerance_bpm=tolerance_bpm,
    )


def counter_agreement(rows: list[ManualCount]) -> Agreement | None:
    """Aynı videoyu iki kişi saydıysa sayan kişilerin birbiriyle uyumu (elle saymanın hata payı).

    İki kişinin saydığı video yoksa None döner.
    """
    by_video: dict[str, list[ManualCount]] = {}
    for row in rows:
        by_video.setdefault(row.video_id, []).append(row)
    first, second = [], []
    for counts in by_video.values():
        if len(counts) >= 2:
            ordered = sorted(counts, key=lambda c: c.counter)
            first.append(ordered[0].bpm)
            second.append(ordered[1].bpm)
    if not first:
        return None
    return agreement(first, second)


def meets_requirement(result: Agreement) -> tuple[bool, str]:
    """REQ-04 kontrolü: Pearson r >= 0,90 ve ortalama mutlak hata <= 10 BPM.

    Döndürür: (geçti mi, kullanıcıya gösterilecek kısa açıklama).
    """
    problems = []
    if result.pearson_r is None:
        problems.append("korelasyon hesaplanamadı (en az 2 ölçüm gerekir)")
    elif result.pearson_r < REQUIRED_PEARSON_R:
        problems.append(f"r = {result.pearson_r:.2f} < {REQUIRED_PEARSON_R:.2f}")
    if result.mae > REQUIRED_MAE_BPM:
        problems.append(f"ortalama hata {result.mae:.1f} BPM > {REQUIRED_MAE_BPM:.0f} BPM")
    if problems:
        return False, "REQ-04 KALDI: " + "; ".join(problems)
    return True, (f"REQ-04 geçti: r = {result.pearson_r:.2f}, ortalama hata {result.mae:.1f} BPM "
                  f"({result.n} ölçüm).")


# Programın ölçebildiği hız aralığı (kalp bandı); dışında kalan elle sayımlar rapora not düşülür.
MEASURABLE_BPM = (config.HEART_BAND_HZ[0] * 60.0, config.HEART_BAND_HZ[1] * 60.0)


@dataclass(frozen=True)
class Pair:
    """Bir videonun elle ve yazılımla ölçülmüş kalp hızı."""

    video_id: str
    manual_bpm: float
    software_bpm: float
    counters: int            # bu videoyu kaç kişi saydı

    @property
    def error(self) -> float:
        """Yazılım - elle (BPM)."""
        return self.software_bpm - self.manual_bpm


@dataclass(frozen=True)
class Comparison:
    """Doğrulamanın tüm sonucu: eşleşen ölçümler, uyum istatistikleri ve eksikler."""

    pairs: list[Pair]
    agreement: Agreement | None
    counters: Agreement | None
    missing: list[str]       # elle sayılmış ama yazılım sonucu bulunamayan videolar
    out_of_band: list[str]   # elle sayım programın ölçebileceği aralığın dışında kalan videolar


def compare(
    rows: list[ManualCount],
    software: dict[str, tuple[float | None, np.ndarray | None]],
    tolerance_bpm: float = DEFAULT_TOLERANCE_BPM,
) -> Comparison:
    """Elle sayımlarla yazılım sonuçlarını video video eşleştirir ve uyumu hesaplar.

    software: video_id -> (videonun tamamının BPM'i, atım zamanları veya None).
    Aynı videoyu birden çok kişi saydıysa kişilerin ortalaması alınır. Yazılım sonucu bulunmayan
    videolar missing listesine yazılır (hata değil: rapora not düşülür).
    """
    by_video: dict[str, list[ManualCount]] = {}
    for row in rows:
        by_video.setdefault(row.video_id, []).append(row)

    pairs, missing, out_of_band = [], [], []
    for video_id, counts in by_video.items():
        result = software.get(video_id)
        if result is None or result[0] is None and result[1] is None:
            missing.append(video_id)
            continue
        whole_bpm, beat_times = result
        manual = float(np.mean([c.bpm for c in counts]))
        values = [software_bpm_for(c, beat_times, whole_bpm) for c in counts]
        usable = [v for v in values if v is not None]
        if not usable:
            missing.append(video_id)
            continue
        if not MEASURABLE_BPM[0] <= manual <= MEASURABLE_BPM[1]:
            out_of_band.append(video_id)
        pairs.append(Pair(video_id, manual, float(np.mean(usable)), len(counts)))

    result = None
    if pairs:
        result = agreement([p.manual_bpm for p in pairs], [p.software_bpm for p in pairs],
                           tolerance_bpm=tolerance_bpm)
    return Comparison(
        pairs=pairs,
        agreement=result,
        counters=counter_agreement(rows),
        missing=sorted(missing),
        out_of_band=sorted(out_of_band),
    )


def report_lines(comparison: Comparison) -> list[str]:
    """Doğrulama sonucunu ekrana yazılacak satırlar hâlinde özetler (Türkçe)."""
    lines = ["KALP ÖLÇÜMÜ DOĞRULAMA RAPORU (T10 / REQ-04)", ""]
    if not comparison.pairs:
        lines += ["Elle sayımlarla eşleşen yazılım sonucu bulunamadı.",
                  "Video adlarının (video_id) iki dosyada da aynı yazıldığından emin olun."]
        if comparison.missing:
            lines.append("Yazılım sonucu bulunamayan videolar: " + ", ".join(comparison.missing))
        return lines

    result = comparison.agreement
    lines.append(f"Karşılaştırılan video sayısı: {result.n}")
    lines.append("")
    lines.append(f"{'Video':<24}{'Elle':>9}{'Yazılım':>10}{'Fark':>9}  Sayan")
    for pair in sorted(comparison.pairs, key=lambda p: p.video_id):
        lines.append(f"{pair.video_id:<24}{pair.manual_bpm:>9.1f}{pair.software_bpm:>10.1f}"
                     f"{pair.error:>+9.1f}  {pair.counters}")
    lines += [
        "",
        f"Pearson korelasyonu (r)        : {result.pearson_r:.3f}" if result.pearson_r is not None
        else "Pearson korelasyonu (r)        : hesaplanamadı",
        f"Ortalama mutlak hata (MAE)     : {result.mae:.2f} BPM",
        f"Sapma (yazılım - elle)         : {result.bias:+.2f} BPM",
        f"Bland-Altman uyum sınırları    : {result.loa_low:+.2f} / {result.loa_high:+.2f} BPM",
        f"{result.tolerance_bpm:.0f} BPM içinde kalan ölçümler  : %{100 * result.within_tolerance:.0f}",
        "",
        meets_requirement(result)[1],
    ]
    if comparison.counters is not None:
        lines += ["",
                  f"Sayan kişilerin birbiriyle farkı: ortalama {comparison.counters.mae:.2f} BPM "
                  f"({comparison.counters.n} videoda iki sayım). Elle saymanın kendi hata payıdır."]
    if comparison.missing:
        lines += ["", "Yazılım sonucu bulunamayan videolar: " + ", ".join(comparison.missing)]
    if comparison.out_of_band:
        lines += ["", f"Elle sayım programın ölçebildiği aralığın "
                      f"({MEASURABLE_BPM[0]:.0f}-{MEASURABLE_BPM[1]:.0f} BPM) dışında kalan videolar: "
                      + ", ".join(comparison.out_of_band)]
    return lines

