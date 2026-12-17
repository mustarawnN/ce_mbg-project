# Toplu analiz betiği.
# Bir klasördeki tüm videoları analiz eder, sonuçları CSV dosyasına yazar. Deney bilgileri ve analiz
# türü (yüzme/kalp) klasördeki metadata.csv dosyasından okunur. Sonuçlar veritabanına da yazılır,
# yani siteden de görülebilir. Çıktı CSV'si doğrulama betiğine doğrudan verilebilir:
#     python scripts/batch_analyze.py data/raw --cikti sonuclar.csv
#     python scripts/validate.py kalp elle_sayim.csv --sonuclar sonuclar.csv
#
# metadata.csv sütunları (her satır bir video):
#   dosya          : klasördeki video dosyasının adı (zorunlu)
#   analiz         : kalp | yuzme (varsayılan kalp)
#   madde          : madde adı (kontrol grubunda boş bırakılabilir)
#   doz, doz_birimi: sayı ve birim (varsayılan mg/L)
#   kontrol        : evet/hayır
#   sicaklik_c, yas_gun, boy_mm, sabitleme, bekleme_dk, seri, not : isteğe bağlı
#
# Bir video hata verirse diğerleri devam eder; hata CSV'ye ve ekrana yazılır.
# Sorumlu: Ali
#   (Kalp doğrulaması için Vahit yazdı; ekip notuna göre Ali'ye haber verilecek.)

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from daphniavision import pipeline                                      # noqa: E402
from daphniavision.pipeline import PipelineError                        # noqa: E402
from daphniavision.schemas import AnalysisType, ExperimentMeta          # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}
METADATA_NAME = "metadata.csv"
COLUMNS = ["video_id", "dosya", "analiz", "madde", "doz", "doz_birimi", "kontrol", "sicaklik_c",
           "bpm", "atim_sayisi", "guvenilirlik", "sure_s", "kalp_bolgesi", "uyarilar",
           "sure_analiz_s", "run_id", "durum", "hata"]


def _yes(value: str) -> bool:
    return str(value).strip().lower() in {"evet", "e", "yes", "y", "1", "true", "dogru", "doğru"}


def _number(value: str | None) -> float | None:
    text = (value or "").strip().replace(",", ".")
    return float(text) if text else None


def read_metadata(folder: Path) -> list[dict[str, str]]:
    """Klasördeki metadata.csv'yi okur. Dosya yoksa FileNotFoundError."""
    path = folder / METADATA_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} bulunamadı. Her videonun deney bilgilerini bu dosyaya yazın.")
    text = path.read_text(encoding="utf-8-sig")
    first = text.splitlines()[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delimiter))
    if not rows or "dosya" not in {(h or "").strip() for h in rows[0]}:
        raise ValueError(f"{path} içinde 'dosya' sütunu yok.")
    return rows


def meta_from_row(row: dict[str, str]) -> ExperimentMeta:
    """metadata.csv satırını ExperimentMeta'ya çevirir."""
    analysis = (row.get("analiz") or "kalp").strip().lower()
    return ExperimentMeta(
        analysis_type=AnalysisType.SWIMMING if analysis.startswith("y") else AnalysisType.HEART,
        substance=(row.get("madde") or "").strip(),
        series_name=(row.get("seri") or "").strip(),
        dose=_number(row.get("doz")),
        dose_unit=(row.get("doz_birimi") or "mg/L").strip() or "mg/L",
        is_control=_yes(row.get("kontrol", "")),
        temperature_c=_number(row.get("sicaklik_c")),
        age_days=_number(row.get("yas_gun")),
        body_length_mm=_number(row.get("boy_mm")),
        fixation_method=(row.get("sabitleme") or "").strip(),
        wait_time_min=_number(row.get("bekleme_dk")),
        notes=(row.get("not") or "").strip(),
    )


def _result_row(row: dict[str, str], meta: ExperimentMeta, name: str) -> dict[str, object]:
    return {
        "video_id": Path(name).stem,
        "dosya": name,
        "analiz": meta.analysis_type.value,
        "madde": meta.substance,
        "doz": "" if meta.dose is None else meta.dose,
        "doz_birimi": meta.dose_unit,
        "kontrol": "evet" if meta.is_control else "hayır",
        "sicaklik_c": "" if meta.temperature_c is None else meta.temperature_c,
    }


def analyze_folder(folder: Path, limit: int | None = None) -> list[dict[str, object]]:
    """Klasördeki videoları sırayla analiz eder; her video için bir sonuç satırı döndürür."""
    rows = read_metadata(folder)
    listed = {(r.get("dosya") or "").strip() for r in rows}
    on_disk = {p.name for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES}
    for name in sorted(on_disk - listed):
        print(f"  ! {name}: {METADATA_NAME} dosyasında yok, atlandı.")

    results: list[dict[str, object]] = []
    for index, row in enumerate(rows[:limit] if limit else rows, start=1):
        name = (row.get("dosya") or "").strip()
        meta = meta_from_row(row)
        out = _result_row(row, meta, name)
        path = folder / name
        print(f"[{index}/{len(rows)}] {name} ...", end=" ", flush=True)
        if not path.exists():
            out.update(durum="hata", hata=f"Dosya bulunamadı: {path}")
            print("DOSYA YOK")
            results.append(out)
            continue
        started = time.time()
        try:
            result = pipeline.run(path, meta, original_name=name)
        except (PipelineError, Exception) as exc:                       # noqa: BLE001
            out.update(durum="hata", hata=str(exc), sure_analiz_s=round(time.time() - started, 1))
            print(f"HATA: {exc}")
        else:
            heart = result.heart
            out.update(
                durum="tamam",
                run_id=result.run_id,
                sure_analiz_s=round(time.time() - started, 1),
                uyarilar="; ".join(w.code for w in result.warnings),
                bpm="" if heart is None else round(heart.bpm, 1),
                atim_sayisi="" if heart is None else heart.beat_count,
                guvenilirlik="" if heart is None else round(heart.reliability, 2),
                sure_s="" if heart is None else round(heart.duration_s, 1),
                kalp_bolgesi="" if heart is None else heart.roi_source,
            )
            print("tamam" if heart is None else f"{heart.bpm:.1f} BPM")
        results.append(out)
    return results


def write_csv(results: list[dict[str, object]], path: Path) -> None:
    """Sonuçları CSV'ye yazar (doğrulama betiğinin okuyabileceği biçim)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in results:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DaphniaVision toplu analiz")
    parser.add_argument("klasor", help="videoların ve metadata.csv'nin bulunduğu klasör")
    parser.add_argument("--cikti", help="sonuç CSV dosyası (varsayılan: klasör/sonuclar.csv)")
    parser.add_argument("--adet", type=int, help="yalnız ilk N videoyu analiz et (deneme için)")
    args = parser.parse_args(argv)

    folder = Path(args.klasor)
    output = Path(args.cikti) if args.cikti else folder / "sonuclar.csv"
    try:
        results = analyze_folder(folder, limit=args.adet)
    except (FileNotFoundError, ValueError) as exc:
        print(f"HATA: {exc}")
        return 2

    write_csv(results, output)
    done = sum(1 for r in results if r.get("durum") == "tamam")
    failed = len(results) - done
    print(f"\n{len(results)} videodan {done} tanesi analiz edildi, {failed} tanesi hata verdi.")
    print(f"Sonuçlar: {output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
