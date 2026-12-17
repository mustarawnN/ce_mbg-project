# Toplu analiz betiği testleri (scripts/batch_analyze.py).
# Bir klasördeki bütün videoları sırayla analiz eder ve sonuçları CSV'ye yazar. Deney bilgileri
# klasördeki metadata.csv dosyasından okunur. Çıktı CSV'si doğrulama betiğine (scripts/validate.py)
# doğrudan verilebilir.
# Sorumlu: Ali'nin dosyası; kalp doğrulaması için Vahit yazdı (ekip notuna göre haber verilecek).

import csv
import importlib.util
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from daphniavision import config, pipeline
from daphniavision.schemas import AnalysisType, HeartMetrics, LineOutput

METADATA = (
    "dosya,analiz,madde,doz,doz_birimi,kontrol,sicaklik_c,seri,not\n"
    "a.avi,kalp,,,,evet,22,deneme,\n"
    "b.avi,kalp,kafein,50,mg/L,hayır,22,deneme,ikinci birey\n"
)


def _script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "batch_analyze.py"
    spec = importlib.util.spec_from_file_location("batch_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def video_file(tmp_path) -> Path:
    """Küçük, gerçek bir video dosyası (ön işleme bunu okuyabilmeli)."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 256, (120, 160)).astype(np.float32), (0, 0), 2)
    base = cv2.normalize(base, None, 30, 220, cv2.NORM_MINMAX).astype(np.uint8)
    path = tmp_path / "kaynak.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
    for _ in range(30):
        writer.write(cv2.cvtColor(base, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


@pytest.fixture
def folder(tmp_path, monkeypatch, video_file):
    """İki videoluk bir deney klasörü ve geçici veritabanı."""
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "NORMALIZED_DIR", tmp_path / "normalized")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    data = tmp_path / "deney"
    data.mkdir()
    for name in ("a.avi", "b.avi"):
        (data / name).write_bytes(video_file.read_bytes())
    (data / "metadata.csv").write_text(METADATA, encoding="utf-8")
    return data


@pytest.fixture
def fake_heart(monkeypatch):
    """Kalp hattı yerine hızlı sahte hat: testler gerçek analiz süresini beklemesin."""
    def analyze(video, meta, overrides=None, progress=None):
        if progress:
            progress(1.0, "bitti")
        return LineOutput(heart=HeartMetrics(bpm=61.5, beat_count=20, reliability=0.9,
                                             method="mean_intensity", duration_s=20.0))

    module = types.ModuleType("fake_heart_line")
    module.analyze = analyze
    monkeypatch.setitem(sys.modules, "fake_heart_line", module)
    monkeypatch.setattr(pipeline, "LINE_ENTRYPOINTS",
                        {**pipeline.LINE_ENTRYPOINTS, AnalysisType.HEART: ("fake_heart_line", "analyze")})
    return analyze


def _rows(path: Path):
    return list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))


# ---------------------------------------------------------------------------

def test_analyzes_every_video_and_writes_a_csv(folder, fake_heart, capsys):
    out = folder.parent / "sonuclar.csv"
    code = _script().main([str(folder), "--cikti", str(out)])
    assert code == 0
    rows = _rows(out)
    assert [r["video_id"] for r in rows] == ["a", "b"]
    assert float(rows[0]["bpm"]) == pytest.approx(61.5)
    assert rows[0]["kontrol"] == "evet" and rows[1]["madde"] == "kafein"
    assert rows[1]["doz"] == "50.0"
    assert rows[0]["durum"] == "tamam"
    assert "2" in capsys.readouterr().out                     # kaç video analiz edildiği yazılır


def test_results_can_be_used_by_the_validation_script(folder, fake_heart):
    out = folder.parent / "sonuclar.csv"
    _script().main([str(folder), "--cikti", str(out)])
    headers = _rows(out)[0].keys()
    assert {"video_id", "bpm"} <= set(headers)                # doğrulama betiğinin aradığı sütunlar


def test_a_broken_video_does_not_stop_the_batch(folder, fake_heart, capsys):
    (folder / "bozuk.avi").write_bytes(b"bu bir video degil")
    (folder / "metadata.csv").write_text(METADATA + "bozuk.avi,kalp,,,,evet,22,deneme,\n",
                                         encoding="utf-8")
    out = folder.parent / "sonuclar.csv"
    code = _script().main([str(folder), "--cikti", str(out)])
    rows = _rows(out)
    assert code == 1                                          # en az bir video başarısız
    assert len(rows) == 3
    broken = [r for r in rows if r["video_id"] == "bozuk"][0]
    assert broken["durum"] == "hata" and broken["hata"]
    assert all(r["durum"] == "tamam" for r in rows if r["video_id"] in ("a", "b"))


def test_a_video_missing_from_metadata_is_reported(folder, fake_heart, capsys):
    (folder / "c.avi").write_bytes((folder / "a.avi").read_bytes())
    _script().main([str(folder), "--cikti", str(folder.parent / "s.csv")])
    assert "c.avi" in capsys.readouterr().out                 # metadata.csv'de olmayan video


def test_missing_metadata_file_is_explained(tmp_path, capsys):
    (tmp_path / "bos").mkdir()
    code = _script().main([str(tmp_path / "bos"), "--cikti", str(tmp_path / "s.csv")])
    assert code == 2
    assert "metadata.csv" in capsys.readouterr().out
