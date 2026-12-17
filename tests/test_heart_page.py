# Kalp sonuç sayfası testleri: çizim yardımcıları (heart/display.py) ve sayfanın kendisi
# (app/pages/3_Kalp_Sonucu.py, Streamlit'in AppTest aracıyla, tarayıcı açmadan).
# Sayfa testleri sentetik videoyu Ali'nin pipeline.run() akışından geçirip geçici bir veritabanına yazar.
# Sorumlu: Mustafa

from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from daphniavision import config, pipeline
from daphniavision.heart.display import beats_csv, overlay_image, signal_figure, spectrum_figure
from video_helpers import read_video
from daphniavision.schemas import AnalysisType, ExperimentMeta
from synthetic import make_heart_video

PAGE = str(Path(__file__).resolve().parents[1] / "app" / "pages" / "3_Kalp_Sonucu.py")
HEART_META = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True)


# ---------------------------------------------------------------------------
# Çizim yardımcıları — heart/display.py
# ---------------------------------------------------------------------------

def _frame_heatmap_roi():
    frame = np.full((40, 50), 120, np.uint8)
    heatmap = np.zeros((40, 50), np.float32)
    heatmap[10:20, 10:20] = 0.8
    roi = np.zeros((40, 50), bool)
    roi[10:20, 10:20] = True
    return frame, heatmap, roi


def test_overlay_image_is_an_enlarged_color_image():
    frame, heatmap, roi = _frame_heatmap_roi()
    img = overlay_image(frame, heatmap, roi, width=200)
    assert img.dtype == np.uint8 and img.shape == (160, 200, 3)


def test_overlay_image_colors_the_heart_but_not_the_background():
    frame, heatmap, roi = _frame_heatmap_roi()
    plain = overlay_image(frame, width=200)
    img = overlay_image(frame, heatmap, None, width=200)
    assert np.array_equal(img[0:20, 0:20], plain[0:20, 0:20])          # ısı yok: gri kalır
    assert not np.array_equal(img[55:65, 55:65], plain[55:65, 55:65])  # kalp: renklenir


def test_overlay_image_draws_the_roi_outline():
    frame, heatmap, roi = _frame_heatmap_roi()
    plain = overlay_image(frame, width=200)
    img = overlay_image(frame, None, roi, width=200)
    changed = np.any(img != plain, axis=2)
    assert changed.any()
    assert not changed[60:70, 60:70].any()           # yalnız kenar çizilir, içi boyanmaz


def test_signal_figure_marks_every_beat():
    t = np.arange(300) / 30.0
    beats = np.array([1.0, 2.0, 3.0])
    fig = signal_figure(t, np.sin(2 * np.pi * t), beats)
    assert isinstance(fig, go.Figure)
    markers = [tr for tr in fig.data if tr.mode == "markers"]
    assert len(markers) == 1 and len(markers[0].x) == 3


def test_spectrum_figure_shows_bpm_axis_and_marks_the_result():
    freqs = np.linspace(0, 15, 301)
    power = np.exp(-((freqs - 1.0) ** 2) / 0.01)
    fig = spectrum_figure(freqs, power, bpm=60.0)
    x = np.asarray(fig.data[0].x)
    lo, hi = config.HEART_BAND_HZ
    assert x.min() >= lo * 60 - 1e-9 and x.max() <= hi * 60 + 1e-9   # yalnız kalp bandı, BPM cinsinden
    assert any("60" in (a.text or "") for a in fig.layout.annotations)


def test_beats_csv_lists_times_and_intervals():
    text = beats_csv(np.array([0.5, 1.5, 2.6])).decode("utf-8-sig")
    lines = text.strip().splitlines()
    assert len(lines) == 4                                 # başlık + 3 atım
    assert lines[2].split(",")[1:] == ["1.500", "1.000"]   # zaman, önceki atımdan süre
    assert lines[1].split(",")[2] == ""                    # ilk atımın öncesi yok


# ---------------------------------------------------------------------------
# Sayfa — app/pages/3_Kalp_Sonucu.py
# ---------------------------------------------------------------------------

def _temporary_preprocess(video_path, meta, progress):
    return read_video(video_path)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Geçici veritabanı + artefakt klasörü; analiz() ile sentetik bir videoyu kaydeder."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "deneme.db", raising=False)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs", raising=False)
    monkeypatch.setattr(pipeline, "PREPROCESS_ENTRYPOINT", (__name__, "_temporary_preprocess"))

    def analyze(video):
        path = tmp_path / f"v{np.random.randint(1e9)}.avi"
        h, w = video.frames.shape[1:]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), video.fps, (w, h))
        for frame in video.frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        writer.release()
        return pipeline.run(path, HEART_META)

    return analyze


def _open(run_id=None):
    app = AppTest.from_file(PAGE, default_timeout=60)
    if run_id is not None:
        app.session_state["current_run_id"] = run_id
    return app.run()


def test_page_shows_metrics_charts_and_heart_image(site, heart_video):
    result = site(heart_video)
    app = _open(result.run_id)
    assert not app.exception
    labels = {m.label: m.value for m in app.metric}
    assert {"Kalp hızı (BPM)", "Atım sayısı", "Ritim düzensizliği", "Güvenilirlik"} <= set(labels)
    assert labels["Atım sayısı"] == str(result.heart.beat_count)
    assert len(app.get("plotly_chart")) == 2
    assert len(app.get("image")) >= 1


def test_page_without_heart_shows_error_and_image(site):
    result = site(make_heart_video(beat_amplitude=0.0, size_pulse=0.0, distractor_depth=0.0))
    app = _open(result.run_id)
    assert not app.exception
    assert any("elle" in e.value for e in app.error)
    assert len(app.metric) == 0
    assert len(app.get("plotly_chart")) == 1               # görüntü, kalbin çizileceği alanda gösterilir


REANALYZE_LABEL = "Bu bölgeyle yeniden analiz et"
FIX_ROI_LABEL = "Kalp bölgesini elle düzelt"


def _button(app, label):
    return next((b for b in app.button if b.label == label), None)


def test_page_without_heart_offers_drawing_the_heart(site):
    # Kalp bulunamazsa kullanıcı görüntünün üstüne kalbi çizebilmeli; çizmeden düğme çalışmamalı.
    result = site(make_heart_video(beat_amplitude=0.0, size_pulse=0.0, distractor_depth=0.0))
    app = _open(result.run_id)
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1               # çizim alanı
    button = _button(app, REANALYZE_LABEL)
    assert button is not None and button.disabled          # henüz bir şey çizilmedi
    assert not any("yakında" in c.value for c in app.caption)


def test_page_with_heart_can_open_manual_correction(site, heart_video):
    result = site(heart_video)
    app = _open(result.run_id)
    box = next(c for c in app.checkbox if c.label == FIX_ROI_LABEL)
    assert not box.value and _button(app, REANALYZE_LABEL) is None   # varsayılan: kapalı
    box.check().run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 3               # sinyal + spektrum + çizim alanı
    assert _button(app, REANALYZE_LABEL).disabled


def test_page_without_selected_run_offers_recent_heart_results(site, heart_video):
    site(heart_video)
    app = _open()
    assert not app.exception
    assert len(app.selectbox) == 1                         # son kalp sonuçlarından seçim
    assert len(app.metric) == 4                            # en yenisi açılır


def test_page_switches_to_the_result_chosen_in_the_list(site, heart_video):
    # Hatalar (tarayıcıda bulundu): listeden başka sonuç seçilince sayfa eskisinde kalıyor, liste
    # kayboluyordu; düzeltmeden sonra da ilk seçim çalışıp İKİNCİ seçim yok sayılıyordu.
    first = site(heart_video)
    second = site(make_heart_video(bpm=120))
    third = site(make_heart_video(bpm=40))
    app = _open(first.run_id)
    assert app.selectbox[0].value == first.run_id          # açık olan sonuç listede seçili
    for chosen in (second, third, first):
        app.selectbox[0].select(chosen.run_id).run()
        assert not app.exception
        assert app.session_state["current_run_id"] == chosen.run_id
        assert len(app.selectbox) == 1                     # liste görünür kalır
        assert app.selectbox[0].value == chosen.run_id
        assert {m.label: m.value for m in app.metric}["Atım sayısı"] == str(chosen.heart.beat_count)
        app.run()                                          # başka bir etkileşim: seçim korunmalı
        assert app.selectbox[0].value == chosen.run_id


def test_page_with_empty_database_explains_what_to_do(site):
    app = _open()
    assert not app.exception
    assert len(app.info) >= 1 and len(app.metric) == 0


def test_page_offers_the_heart_report_as_pdf(site, heart_video):
    # Sonuç sayfasından tek videonun PDF raporu indirilebilmeli (REQ-09 uyarısı rapordadır).
    result = site(heart_video.to_preprocessed())
    app = _open(result.run_id)
    labels = [b.label for b in app.get("download_button")]
    assert any("PDF" in label for label in labels)
