# Doğrulama betiği.
# Kalp (REQ-04: Pearson r >= 0,90, hata <= 10 BPM):
#   Yazılımın BPM sonuçlarını MBG ekibinin elle saydığı değerlerle karşılaştırır.
#   Pearson r, ortalama mutlak hata ve Bland-Altman sınırlarını hesaplar.
#   Hesabın kendisi daphniavision/analysis/validation.py içindedir; burası yalnız komut satırı arayüzü.
# Yüzme (REQ-02 takip doğruluğu >= %90, REQ-03 yanlış pozitif < %5): yüzme hattı yazıldığında eklenecek.
#
# Kullanım:
#   python scripts/validate.py kalp elle_sayim.csv
#       Yazılım sonuçları veritabanından okunur (her videonun EN SON kalp analizi).
#   python scripts/validate.py kalp elle_sayim.csv --sonuclar sonuclar.csv
#       Yazılım sonuçları CSV'den okunur (scripts/batch_analyze.py çıktısı): video_id, bpm sütunları.
#   --tolerans 10      kaç BPM'lik fark "uyumlu" sayılsın (varsayılan 10)
#   --cikti rapor.txt  raporu dosyaya da yazar
#
# Elle sayım CSV'si (çekim rehberindeki biçim):
#   video_id, sayan_kisi, baslangic_s, bitis_s, atim_sayisi, not
# video_id, videonun dosya adıyla (uzantısız) eşleştirilir; büyük/küçük harf önemsizdir.
# Sorumlu: Mustafa (ölçüm ve istatistik), Vahit yüzme yer gerçeği formatını belirler
#   (kalp doğrulamasını Vahit yazdı)

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from daphniavision import pipeline                                      # noqa: E402
from daphniavision.analysis.validation import (                         # noqa: E402
    DEFAULT_TOLERANCE_BPM,
    compare,
    read_manual_counts,
    report_lines,
)
from daphniavision.schemas import AnalysisType, RunStatus               # noqa: E402
from daphniavision.storage import db                                    # noqa: E402


def _key(name: str) -> str:
    """Video adlarını eşleştirmek için sadeleştirir (uzantı, boşluk ve harf büyüklüğü önemsiz)."""
    return Path(str(name).strip()).stem.strip().lower()


def software_from_db(db_path: str | None = None) -> dict[str, tuple[float | None, np.ndarray | None]]:
    """Veritabanındaki kalp analizlerini video adına göre toplar (her videonun en son analizi).

    Atım zamanları varsa birlikte döndürülür; böylece elle sayımın bakıldığı zaman aralığı
    yazılımda da aynı aralıktan hesaplanabilir.
    """
    results: dict[str, tuple[float | None, np.ndarray | None]] = {}
    runs = db.list_history(analysis_type=AnalysisType.HEART, status=RunStatus.DONE, db_path=db_path)
    for row in runs:                                   # en yeniden eskiye; ilk görülen en günceldir
        key = _key(row.get("original_name") or "")
        if not key or key in results:
            continue
        result = db.load_result(row["run_id"], db_path=db_path)
        if result is None or result.heart is None:
            continue
        beats = pipeline.load_artifacts(result).get("beat_times")
        results[key] = (result.heart.bpm, beats)
    return results


def software_from_csv(path: str | Path) -> dict[str, tuple[float | None, np.ndarray | None]]:
    """Toplu analiz CSV'sinden yazılım sonuçları: video_id ve bpm sütunları."""
    text = Path(path).read_text(encoding="utf-8-sig")
    first = text.splitlines()[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    headers = {(h or "").strip() for h in (reader.fieldnames or [])}
    for column in ("video_id", "bpm"):
        if column not in headers:
            raise ValueError(f"Sonuç dosyasında '{column}' sütunu yok.")
    results: dict[str, tuple[float | None, np.ndarray | None]] = {}
    for row in reader:
        value = (row.get("bpm") or "").strip().replace(",", ".")
        if not value:
            continue
        results[_key(row["video_id"])] = (float(value), None)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DaphniaVision doğrulama betiği")
    parser.add_argument("analiz", choices=["kalp", "yuzme"], help="hangi hat doğrulanacak")
    parser.add_argument("elle_sayim", help="elle sayım CSV dosyası")
    parser.add_argument("--sonuclar", help="yazılım sonuçları CSV'si (yoksa veritabanı kullanılır)")
    parser.add_argument("--db", help="veritabanı dosyası (yoksa projenin veritabanı)")
    parser.add_argument("--tolerans", type=float, default=DEFAULT_TOLERANCE_BPM,
                        help="uyumlu sayılan en büyük fark (BPM)")
    parser.add_argument("--cikti", help="raporun yazılacağı dosya")
    args = parser.parse_args(argv)

    if args.analiz == "yuzme":
        print("Yüzme doğrulaması henüz yazılmadı (yüzme hattı bitince eklenecek).")
        return 2

    rows = read_manual_counts(args.elle_sayim)
    normalized = [type(row)(_key(row.video_id), row.counter, row.start_s, row.end_s, row.beats, row.note)
                  for row in rows]
    software = (software_from_csv(args.sonuclar) if args.sonuclar
                else software_from_db(args.db))
    comparison = compare(normalized, software, tolerance_bpm=args.tolerans)

    text = "\n".join(report_lines(comparison))
    print(text)
    if args.cikti:
        Path(args.cikti).write_text(text + "\n", encoding="utf-8")
        print(f"\nRapor yazıldı: {args.cikti}")

    if comparison.agreement is None:
        return 1
    from daphniavision.analysis.validation import meets_requirement
    return 0 if meets_requirement(comparison.agreement)[0] else 1


if __name__ == "__main__":
    raise SystemExit(main())
