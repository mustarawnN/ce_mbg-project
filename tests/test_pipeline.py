"""Pipeline testleri: gerçek ön işleme + sahte hatlarla uçtan uca run().

Vahit ve Mustafa'nın analyze() fonksiyonları yerine aynı sözleşmeye uyan sahte fonksiyonlar kullanılır.

Sorumlu: Ali
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from daphniavision import config, pipeline  # noqa: E402
from daphniavision.schemas import (  # noqa: E402
    WELL_LABELS,
    AnalysisType,
    AnalysisWarning,
    ExperimentMeta,
    HeartMetrics,
    LineOutput,
    LocomotionMetrics,
    PreprocessedVideo,
    RunStatus,
    WellAssignment,
)
from daphniavision.storage import db  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "NORMALIZED_DIR", tmp_path / "normalized")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    return tmp_path


@pytest.fixture
def video_file(tmp_path) -> Path:
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 256, (120, 160)).astype(np.float32), (0, 0), 2)
    base = cv2.normalize(base, None, 30, 220, cv2.NORM_MINMAX).astype(np.uint8)
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 120))
    for _ in range(30):
        writer.write(cv2.cvtColor(base, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


@pytest.fixture
def fake_lines(monkeypatch):
    """Sözleşmeye uyan sahte kalp ve yüzme hatları."""
    seen: dict[str, PreprocessedVideo] = {}

    def heart_analyze(video, meta, overrides, progress):
        seen["heart"] = video
        progress(0.5, "kalp_sinyali")
        n = len(video.timestamps)
        return LineOutput(
            heart=HeartMetrics(bpm=240.0, beat_count=80, reliability=0.9, bpm_peaks=238.0, roi_source="auto"),
            warnings=[AnalysisWarning("test", "sahte uyarı")],
            artifacts={"signal": np.ones(n), "frame0": video.frames[0]},  # kare görünümü (memmap) bilerek
        )

    def swim_analyze(video, meta, overrides, progress):
        seen["swim"] = video
        return LineOutput(wells=[
            LocomotionMetrics(w, 1.0, 2.0, 100.0, 5.0, False, 0.95, group="g", dose=1.0) for w in WELL_LABELS
        ])

    heart_mod = types.ModuleType("fake_heart")
    heart_mod.analyze = heart_analyze
    swim_mod = types.ModuleType("fake_swim")
    swim_mod.analyze = swim_analyze
    monkeypatch.setitem(sys.modules, "fake_heart", heart_mod)
    monkeypatch.setitem(sys.modules, "fake_swim", swim_mod)
    monkeypatch.setattr(pipeline, "LINE_ENTRYPOINTS", {
        AnalysisType.HEART: ("fake_heart", "analyze"),
        AnalysisType.SWIMMING: ("fake_swim", "analyze"),
    })
    return seen


def heart_meta() -> ExperimentMeta:
    return ExperimentMeta(AnalysisType.HEART, "kafein", series_name="S1", dose=5.0)


def test_heart_run_end_to_end(env, video_file, fake_lines):
    steps: list[tuple[float, str]] = []
    result = pipeline.run(video_file, heart_meta(), progress=lambda f, s: steps.append((f, s)))

    assert result.status is RunStatus.DONE and result.heart.bpm == 240.0
    assert [s for _, s in steps][0] == "on_isleme" and steps[-1] == (1.0, "tamamlandi")
    assert all(b >= a for (a, _), (b, _) in zip(steps, steps[1:]))  # ilerleme geri gitmez

    # Hatta giden video sözleşmeye uygun
    video = fake_lines["heart"]
    assert video.scale == 0.5 and video.motion is not None

    # Run klasörü: artefaktlar + ön işleme özeti, geçici kareler silinmiş
    run_dir = Path(result.artifacts_dir)
    arts = pipeline.load_artifacts(result)
    assert {"signal", "pre_timestamps", "pre_motion", "pre_bad_frames"} <= set(arts)
    summary = json.loads((run_dir / "preprocess.json").read_text(encoding="utf-8"))
    assert summary["scale"] == 0.5 and summary["settings"]["clahe"] is True
    assert not (run_dir / "work").exists() or not any((run_dir / "work").iterdir())

    # Veritabanı: sonuç, uyarı ve video bilgisi
    loaded = db.load_result(result.run_id)
    assert loaded.heart.bpm_peaks == 238.0 and loaded.heart.roi_source == "auto"
    assert any(w.code == "test" for w in loaded.warnings)
    assert db.get_video(result.video_id)["fps"] == pytest.approx(30.0, rel=0.01)


def test_swimming_run_stores_24_wells(env, video_file, fake_lines):
    meta = ExperimentMeta(AnalysisType.SWIMMING, "etanol",
                          plate_map={w: WellAssignment(group="g", dose=1.0) for w in WELL_LABELS})
    result = pipeline.run(video_file, meta)
    assert fake_lines["swim"].frames_enhanced is None
    loaded = db.load_result(result.run_id)
    assert len(loaded.wells) == 24 and loaded.meta.plate_map["A1"].dose == 1.0


def test_missing_line_marks_run_failed(env, video_file, monkeypatch):
    monkeypatch.setattr(pipeline, "LINE_ENTRYPOINTS", {
        AnalysisType.HEART: ("daphniavision", "olmayan_fonksiyon"),
        AnalysisType.SWIMMING: ("daphniavision", "olmayan_fonksiyon"),
    })
    with pytest.raises(pipeline.StageNotReadyError) as exc:
        pipeline.run(video_file, heart_meta())
    run = db.get_run(exc.value.run_id)
    assert run["status"] == RunStatus.FAILED.value and "henüz hazır değil" in run["error"]


def test_invalid_meta_is_rejected_before_db(env, video_file):
    bad = ExperimentMeta(AnalysisType.HEART, "kafein")  # doz yok, kontrol değil
    with pytest.raises(pipeline.PipelineError):
        pipeline.run(video_file, bad)
    assert not (env / "test.db").exists()  # doğrulama veritabanına dokunmadan önce yapılır


def test_store_false_writes_no_db(env, video_file, fake_lines):
    result = pipeline.run(video_file, heart_meta(), store=False)
    assert result.heart.bpm == 240.0
    assert not (env / "test.db").exists()
