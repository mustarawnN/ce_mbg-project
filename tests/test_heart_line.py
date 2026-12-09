# Kalp hattının giriş fonksiyonu heart.analyze() testleri (Ali'nin pipeline sözleşmesi).
# analyze(video, meta, overrides, progress) -> LineOutput
# Son test, Ali'nin pipeline.run() fonksiyonuyla videodan veritabanına uçtan uca akışı dener.
# Ali'nin ön işlemesi henüz yazılmadığı için orada geçici video okuyucumuz kullanılır.
# Testler koddan ÖNCE yazıldı: fonksiyon yazılana kadar SKIPPED görünürler (bkz. conftest.py).
# Sorumlu: Mustafa

import cv2
import numpy as np
import pytest

from daphniavision import config, pipeline
from daphniavision.heart import analyze
from daphniavision.heart.roi import circle_roi
from daphniavision.heart.video_reader import read_video
from daphniavision.schemas import (
    AnalysisType,
    AnalysisWarning,
    ExperimentMeta,
    HeartMetrics,
    LineOutput,
    Overrides,
    Severity,
)
from synthetic import make_heart_video

HEART_META = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True)


def _no_heart_video():
    """Kalbi ve bozucusu olmayan video (kalp görünmüyor durumu)."""
    return make_heart_video(beat_amplitude=0.0, size_pulse=0.0, distractor_depth=0.0)


def test_analyze_returns_line_output_with_heart_metrics(heart_video):
    out = analyze(heart_video.to_preprocessed(), HEART_META)
    assert isinstance(out, LineOutput)
    assert isinstance(out.heart, HeartMetrics)
    assert out.heart.bpm == pytest.approx(heart_video.bpm, abs=3.0)
    assert out.heart.method in ("mean_intensity", "optical_flow")
    assert out.wells == []                               # kalp sonucunda kuyucuk olmaz
    assert all(isinstance(w, AnalysisWarning) for w in out.warnings)


def test_analyze_artifacts_can_be_saved_by_the_pipeline(heart_video):
    out = analyze(heart_video.to_preprocessed(), HEART_META)
    n = heart_video.frames.shape[0]
    a = out.artifacts
    assert a["signal"].shape == a["timestamps"].shape == a["signal_clean"].shape == (n,)
    assert a["roi_mask"].shape == a["heatmap"].shape == a["reference_frame"].shape == heart_video.frames.shape[1:]
    assert a["roi_mask"].dtype == bool
    assert len(a["beat_times"]) == out.heart.beat_count
    assert a["spectrum_freqs"].shape == a["spectrum_power"].shape
    # pipeline .npz'ye allow_pickle=False ile yazar: nesne (object) dizi olmamalı
    assert all(np.asarray(v).dtype != object for v in a.values())


def test_analyze_uses_the_roi_drawn_by_the_user(heart_video):
    mask = circle_roi(heart_video.frames.shape[1:], heart_video.heart_center, radius=10)
    out = analyze(heart_video.to_preprocessed(), HEART_META, Overrides(roi_mask=mask))
    assert np.array_equal(out.artifacts["roi_mask"], mask)
    assert "heatmap" not in out.artifacts                # elle çizimde ısı haritası hesaplanmaz
    assert out.heart.bpm == pytest.approx(heart_video.bpm, abs=3.0)


def test_analyze_method_can_be_chosen_with_overrides(heart_video):
    overrides = Overrides(extra={"heart_method": "mean_intensity"})
    out = analyze(heart_video.to_preprocessed(), HEART_META, overrides)
    assert out.heart.method == "mean_intensity"


def test_analyze_without_heart_asks_for_manual_roi():
    video = _no_heart_video()
    out = analyze(video.to_preprocessed(), HEART_META)
    assert out.heart is None
    codes = {w.code: w for w in out.warnings}
    assert "roi_not_found" in codes and codes["roi_not_found"].severity is Severity.ERROR
    # Site kullanıcının kalbi çizebileceği bir görüntü göstermeli
    assert out.artifacts["reference_frame"].shape == video.frames.shape[1:]


def test_analyze_reports_progress_up_to_one(heart_video):
    calls = []
    analyze(heart_video.to_preprocessed(), HEART_META, progress=lambda f, s: calls.append((f, s)))
    fractions = [f for f, _ in calls]
    assert len(calls) >= 3
    assert all(0.0 <= f <= 1.0 for f in fractions)
    assert fractions == sorted(fractions)                # geri gitmemeli
    assert fractions[-1] == 1.0
    assert all(isinstance(s, str) and s for _, s in calls)


@pytest.mark.parametrize(
    "meta, overrides",
    [
        (ExperimentMeta(analysis_type=AnalysisType.SWIMMING, substance="x"), None),
        (HEART_META, Overrides(extra={"heart_method": "frame_diff"})),
        (HEART_META, Overrides(roi_mask=np.ones((10, 10), bool))),      # kare boyutunda değil
    ],
    ids=["yuzme_meta", "bilinmeyen_yontem", "yanlis_boyutlu_roi"],
)
def test_analyze_rejects_invalid_input(heart_video, meta, overrides):
    with pytest.raises(ValueError):
        analyze(heart_video.to_preprocessed(), meta, overrides)


# ---------------------------------------------------------------------------
# Ali'nin pipeline.run() ile uçtan uca: video dosyası -> veritabanı + artefakt dosyası
# ---------------------------------------------------------------------------

def _temporary_preprocess(video_path, meta, progress):
    """Ali'nin preprocessing.preprocess() yazılana kadar yerine geçen ön işleme (yalnız video okuma)."""
    progress(0.0, "video_okunuyor")
    video = read_video(video_path)
    progress(1.0, "video_okundu")
    return video


def test_pipeline_runs_heart_line_end_to_end(tmp_path, monkeypatch, heart_video):
    from daphniavision.storage import db

    path = tmp_path / "kalp.avi"
    h, w = heart_video.frames.shape[1:]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), heart_video.fps, (w, h))
    for frame in heart_video.frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()

    monkeypatch.setattr(pipeline, "PREPROCESS_ENTRYPOINT", (__name__, "_temporary_preprocess"))
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs", raising=False)
    db_path = tmp_path / "deneme.db"

    result = pipeline.run(path, HEART_META, db_path=db_path)
    assert result.heart.bpm == pytest.approx(heart_video.bpm, abs=3.0)

    loaded = db.load_result(result.run_id, db_path=db_path)
    assert loaded.heart.bpm == pytest.approx(result.heart.bpm)
    assert loaded.heart.reliability == pytest.approx(result.heart.reliability)
    assert "heatmap" in pipeline.load_artifacts(result)
