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
from video_helpers import read_video
from daphniavision.schemas import (
    AnalysisType,
    AnalysisWarning,
    ExperimentMeta,
    HeartMetrics,
    LineOutput,
    Overrides,
    QualityFlags,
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


def _with_quality(video, codes):
    """Sentetik videoyu, ön işlemenin verdiği uyarılarla birlikte PreprocessedVideo yapar."""
    pre = video.to_preprocessed()
    n = pre.frames.shape[0]
    zeros = np.zeros(n, bool)
    pre.quality = QualityFlags(
        blurry=zeros.copy(), too_dark=zeros.copy(), too_bright=zeros.copy(), out_of_frame=zeros.copy(),
        warnings=[AnalysisWarning(code, f"ön işleme: {code}") for code in codes],
    )
    return pre


@pytest.mark.parametrize("video_kwargs, code", [
    ({"fps": 20.0}, "low_fps"),
    ({"n_frames": 150}, "short_recording"),
])
def test_analyze_warns_about_the_recording_when_preprocessing_did_not(heart_video_factory, video_kwargs, code):
    # Kalp hattı tek başına da (ön işlemesiz) kayıt koşulu uyarısı verebilmeli.
    out = analyze(heart_video_factory(**video_kwargs).to_preprocessed(), HEART_META)
    assert code in {w.code for w in out.warnings}


@pytest.mark.parametrize("video_kwargs, code", [
    ({"fps": 20.0}, "low_fps"),
    ({"n_frames": 150}, "short_recording"),
])
def test_analyze_does_not_repeat_a_warning_preprocessing_already_gave(heart_video_factory, video_kwargs, code):
    # Ali'nin ön işlemesi aynı kodu veriyor; pipeline iki listeyi birleştirdiği için kullanıcı
    # uyarıyı iki kez görürdü. Ön işleme uyardıysa kalp hattı susar.
    video = heart_video_factory(**video_kwargs)
    out = analyze(_with_quality(video, [code]), HEART_META)
    assert [w.code for w in out.warnings].count(code) == 0


def test_analyze_keeps_its_own_warnings_that_preprocessing_does_not_give(heart_video_factory):
    # Yalnız ön işlemenin ürettiği kodlar susturulur; kalp hattına özel uyarılar kalır.
    video = heart_video_factory(fps=20.0, n_frames=150)      # hem düşük FPS hem kısa kayıt
    out = analyze(_with_quality(video, ["low_fps"]), HEART_META)
    codes = [w.code for w in out.warnings]
    assert "low_fps" not in codes                            # ön işleme zaten uyardı
    assert "short_recording" in codes                        # bunu ön işleme vermedi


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


def test_analyze_warns_when_the_measured_rate_is_light_flicker(heart_video):
    # Bütün görüntü 3 Hz'de yanıp sönerse (Kontrol 13, 19, 20) program bunu kalp sanabiliyordu.
    video = heart_video
    frames = video.frames.astype(float) + 25 * np.sin(2 * np.pi * 3.0 * np.asarray(video.timestamps))[:, None, None]
    pre = video.to_preprocessed()
    pre.frames = np.clip(frames, 0, 255).astype(np.uint8)
    out = analyze(pre, HEART_META)
    codes = {w.code: w for w in out.warnings}
    assert "illumination_flicker" in codes
    assert codes["illumination_flicker"].severity is Severity.ERROR


def test_analyze_does_not_warn_about_flicker_on_a_clean_video(heart_video):
    out = analyze(heart_video.to_preprocessed(), HEART_META)
    assert "illumination_flicker" not in {w.code for w in out.warnings}


def test_analyze_measures_a_slowed_heart_when_the_region_is_drawn(heart_video_factory):
    # Yüksek dozda madde kalbi yavaşlatabilir. Referans videolardaki en yavaş kalp 32 BPM; ölçüm
    # bandının alt ucu 20 BPM olduğu için bunun altı da ölçülebilmeli.
    # Kalbi ARAMA bandı 30 BPM'de kaldığından böyle bir kalp otomatik bulunamaz; kullanıcı bölgeyi
    # elle çizer (sonuç sayfasındaki "Kalbi elle işaretleyin") ve ölçüm yapılır.
    video = heart_video_factory(bpm=24.0, n_frames=1800)        # 60 sn, 24 atım
    mask = circle_roi(video.frames.shape[1:], video.heart_center, radius=12)
    out = analyze(video.to_preprocessed(), HEART_META, Overrides(roi_mask=mask))
    assert out.heart is not None
    assert out.heart.bpm == pytest.approx(24.0, abs=3.0)


def test_a_slowed_heart_is_not_found_automatically_and_asks_for_drawing(heart_video_factory):
    # Otomatik arama 30 BPM'in altını görmez: program sessizce yanlış sonuç vermek yerine
    # kullanıcıdan kalbi çizmesini ister.
    video = heart_video_factory(bpm=24.0, n_frames=1800)
    out = analyze(video.to_preprocessed(), HEART_META)
    assert out.heart is None
    assert "roi_not_found" in {w.code for w in out.warnings}


@pytest.mark.parametrize("overrides, expected", [
    (None, "auto"),
    ("manual", "manual"),
])
def test_analyze_records_how_the_heart_region_was_found(heart_video, overrides, expected):
    # Sonuç kaydında ve raporda "otomatik bulundu / elle çizildi" yazabilmek için.
    if overrides == "manual":
        mask = circle_roi(heart_video.frames.shape[1:], heart_video.heart_center, radius=10)
        out = analyze(heart_video.to_preprocessed(), HEART_META, Overrides(roi_mask=mask))
    else:
        out = analyze(heart_video.to_preprocessed(), HEART_META)
    assert out.heart.roi_source == expected
