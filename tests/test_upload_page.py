# Video Yükle sayfası testleri (app/pages/1_Video_Yukle.py), Streamlit'in AppTest aracıyla.
# Buradaki konu: kullanıcının kalp bölgesini ANALİZ BAŞLAMADAN seçebilmesi.
# "Otomatik bul" eski davranış; "Kalbi ben işaretleyeceğim" seçilirse önce çizim ekranı açılır,
# analiz ancak çizilen bölgeyle başlar.
# Sorumlu: Vahit

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from daphniavision import config, pipeline
from daphniavision.schemas import AnalysisType, ExperimentMeta

PAGE = str(Path(__file__).resolve().parents[1] / "app" / "pages" / "1_Video_Yukle.py")
HEART_META = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="etanol", dose=0.5,
                            series_name="deneme", is_control=False)


@pytest.fixture
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "deneme.db", raising=False)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs", raising=False)
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work", raising=False)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "upload", raising=False)
    return tmp_path


def _run_page(**session):
    app = AppTest.from_file(PAGE, default_timeout=120)
    for key, value in session.items():
        app.session_state[key] = value
    return app.run()


def _radio_labels(app):
    return [r.label for r in app.radio]


def test_heart_has_a_choice_between_automatic_and_manual(temp_store):
    app = _run_page()
    app.radio[0].set_value("Kalp atım hızı (mikroskop)").run()      # analiz türü
    choice = next(r for r in app.radio if "Kalp bölgesi" in r.label)
    assert len(choice.options) == 2
    assert any("Otomatik" in o for o in choice.options)
    assert any("ben" in o.lower() for o in choice.options)
    assert "Otomatik" in choice.value                        # varsayılan: eski davranış


def test_the_choice_is_not_shown_for_swimming(temp_store):
    app = _run_page()
    app.radio[0].set_value("Yüzme (24 kuyucuklu plaka)").run()
    assert not any("Kalp bölgesi" in label for label in _radio_labels(app))


def _write_video(path, frames, fps):
    h, w = frames.shape[1:]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


@pytest.fixture
def waiting_video(temp_store, heart_video):
    """Kullanıcı videoyu yükledi ve 'kalbi ben işaretleyeceğim' dedi: çizim bekleniyor."""
    path = _write_video(temp_store / "kalp.avi", heart_video.frames, heart_video.fps)
    return {"video_path": str(path), "meta": HEART_META, "original_name": "kalp.avi"}


def test_drawing_screen_opens_instead_of_analysis(waiting_video):
    app = _run_page(manual_roi_pending=waiting_video)
    text = " ".join(m.value for m in app.markdown) + " ".join(h.value for h in app.subheader)
    assert "çizin" in text.lower()
    assert any("analiz et" in b.label.lower() for b in app.button)
    assert not app.exception


def test_drawing_screen_hides_the_upload_form(waiting_video):
    app = _run_page(manual_roi_pending=waiting_video)
    assert not any("Kaydet ve analizi başlat" in b.label for b in app.button)


def test_the_user_can_give_up_and_go_back(waiting_video):
    app = _run_page(manual_roi_pending=waiting_video)
    back = next(b for b in app.button if "vazgeç" in b.label.lower())
    back.click().run()
    assert "manual_roi_pending" not in app.session_state or not app.session_state["manual_roi_pending"]
