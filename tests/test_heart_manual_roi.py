# Kalp bölgesinin elle çizilmesi testleri (daphniavision/heart/manual_roi.py).
# Kullanıcı sonuç sayfasında görüntünün üstüne fareyle şekil çizer (Plotly'nin kement veya dikdörtgen
# seçimi). Streamlit çizilen şekli {"lasso": [{"x": [...], "y": [...]}], "box": [{"x": [x0, x1], "y": [y0, y1]}]}
# biçiminde verir; koordinatlar görüntünün pikselleridir (x sütun, y satır).
# Bu testler şeklin kalp maskesine çevrilmesini, çizim grafiğini ve çizilen bölgeyle yeniden analizi dener.
# Sorumlu: Vahit

from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import pytest

from daphniavision import config, pipeline
from daphniavision.heart.manual_roi import reanalyze_with_roi, roi_figure, selection_to_mask
from video_helpers import read_video
from daphniavision.schemas import AnalysisType, ExperimentMeta
from daphniavision.storage import db

SHAPE = (40, 50)                                # (yükseklik, genişlik) = (satır, sütun)


# ---------------------------------------------------------------------------
# Çizilen şeklin maskeye çevrilmesi — selection_to_mask
# ---------------------------------------------------------------------------

def test_lasso_becomes_a_filled_mask_of_the_frame_size():
    sel = {"lasso": [{"x": [10, 30, 30, 10], "y": [5, 5, 25, 25]}], "box": []}
    mask = selection_to_mask(sel, SHAPE)
    assert mask.dtype == bool and mask.shape == SHAPE
    assert mask[15, 20]                         # içi dolu
    assert not mask[2, 2] and not mask[35, 45]  # dışı boş
    assert 380 <= mask.sum() <= 460             # ~ 21 x 21 piksel


def test_box_becomes_a_rectangle():
    sel = {"lasso": [], "box": [{"x": [30, 10], "y": [20, 5]}]}   # köşelerin sırası önemli değil
    mask = selection_to_mask(sel, SHAPE)
    rows, cols = np.nonzero(mask)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (5, 20, 10, 30)


def test_shape_outside_the_image_is_clipped():
    sel = {"lasso": [], "box": [{"x": [-20, 10], "y": [-5, 100]}]}
    mask = selection_to_mask(sel, SHAPE)
    assert mask.shape == SHAPE
    assert mask[:, :11].all() and not mask[:, 11:].any()


def test_several_shapes_are_joined():
    sel = {
        "lasso": [{"x": [2, 8, 8, 2], "y": [2, 2, 8, 8]}],
        "box": [{"x": [30, 40], "y": [20, 30]}],
    }
    mask = selection_to_mask(sel, SHAPE)
    assert mask[5, 5] and mask[25, 35] and not mask[15, 20]


@pytest.mark.parametrize("sel", [
    None,
    {},
    {"lasso": [], "box": [], "points": []},
    {"lasso": [{"x": [], "y": []}], "box": []},
])
def test_nothing_drawn_gives_no_mask(sel):
    assert selection_to_mask(sel, SHAPE) is None


def test_too_small_shape_is_rejected():
    # Tek tıklama veya çok küçük çizim kalp bölgesi sayılmaz (sinyal birkaç pikselden çıkarılamaz).
    sel = {"lasso": [], "box": [{"x": [10, 11], "y": [10, 11]}]}
    assert selection_to_mask(sel, SHAPE) is None


def test_streamlit_selection_object_is_accepted():
    # Streamlit sözlük gibi davranan bir nesne verir (event.selection); sözlük de nesne de çalışmalı.
    class Selection(dict):
        __getattr__ = dict.__getitem__

    sel = Selection(lasso=[], box=[{"x": [10, 30], "y": [5, 25]}], points=[])
    assert selection_to_mask(sel, SHAPE).sum() > 100


# ---------------------------------------------------------------------------
# Çizim grafiği — roi_figure
# ---------------------------------------------------------------------------

def _frame():
    frame = np.full(SHAPE, 120, np.uint8)
    frame[10:20, 10:20] = 160
    return frame


def test_roi_figure_shows_the_image_in_pixel_coordinates():
    fig = roi_figure(_frame())
    assert isinstance(fig, go.Figure)
    images = [t for t in fig.data if isinstance(t, go.Image)]
    assert len(images) == 1
    assert np.asarray(images[0].z).shape[:2] == SHAPE       # çizilen koordinatlar = kare pikselleri


def test_roi_figure_opens_in_lasso_mode_with_selectable_points():
    # Plotly yalnız seçilebilir nokta varsa çizim olayını gönderir; görünmez bir nokta ızgarası eklenir.
    fig = roi_figure(_frame())
    assert fig.layout.dragmode == "lasso"
    grid = [t for t in fig.data if isinstance(t, go.Scatter)]
    assert len(grid) == 1
    x, y = np.asarray(grid[0].x), np.asarray(grid[0].y)
    assert x.min() <= 2 and x.max() >= SHAPE[1] - 3 and y.min() <= 2 and y.max() >= SHAPE[0] - 3
    assert grid[0].marker.opacity == 0


def test_roi_figure_draws_heatmap_and_current_roi_on_the_image():
    heat = np.zeros(SHAPE, np.float32)
    heat[10:20, 10:20] = 1.0
    roi = np.zeros(SHAPE, bool)
    roi[10:20, 10:20] = True
    plain = np.asarray(next(t for t in roi_figure(_frame()).data if isinstance(t, go.Image)).z)
    drawn = np.asarray(next(t for t in roi_figure(_frame(), heat, roi).data if isinstance(t, go.Image)).z)
    assert not np.array_equal(plain, drawn)


# ---------------------------------------------------------------------------
# Çizilen bölgeyle yeniden analiz — reanalyze_with_roi
# ---------------------------------------------------------------------------

def _temporary_preprocess(video_path, meta, progress):
    return read_video(video_path)


@pytest.fixture
def stored(tmp_path, monkeypatch, heart_video):
    """Sentetik kalp videosunu dosyaya yazar, iş akışından geçirip geçici veritabanına kaydeder."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "deneme.db", raising=False)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs", raising=False)
    monkeypatch.setattr(pipeline, "PREPROCESS_ENTRYPOINT", (__name__, "_temporary_preprocess"))
    path = tmp_path / "kalp.avi"
    h, w = heart_video.frames.shape[1:]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), heart_video.fps, (w, h))
    for frame in heart_video.frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    meta = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True)
    return pipeline.run(path, meta, original_name="kalp.avi")


def _heart_mask_for(result, heart_video):
    """Sentetik videonun gerçek kalp alanını, analizdeki kare boyutuna küçültür."""
    shape = pipeline.load_artifacts(result)["reference_frame"].shape
    mask = cv2.resize(heart_video.heart_mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST)
    return mask.astype(bool)


def test_reanalysis_uses_the_drawn_region_and_keeps_the_old_result(stored, heart_video):
    mask = _heart_mask_for(stored, heart_video)
    stages = []
    new = reanalyze_with_roi(stored, mask, progress=lambda f, s: stages.append(f))

    assert new.run_id != stored.run_id                   # yeni analiz kaydı
    assert new.video_id == stored.video_id               # aynı video
    assert new.heart is not None
    assert abs(new.heart.bpm - heart_video.bpm) <= 3
    art = pipeline.load_artifacts(new)
    assert np.array_equal(art["roi_mask"], mask)         # çizilen bölge kullanıldı
    assert "heatmap" not in art                          # otomatik arama yapılmadı
    assert stages and stages[-1] == pytest.approx(1.0)
    assert db.load_result(stored.run_id).heart is not None   # eski sonuç silinmedi


def test_reanalysis_rejects_a_mask_of_the_wrong_size(stored):
    with pytest.raises(ValueError, match="boyut"):
        reanalyze_with_roi(stored, np.ones((5, 5), bool))


def test_reanalysis_explains_a_missing_video_file(stored, heart_video):
    Path(db.get_video(stored.video_id)["file_path"]).unlink()
    with pytest.raises(FileNotFoundError, match="bulunamadı"):
        reanalyze_with_roi(stored, _heart_mask_for(stored, heart_video))


# ---------------------------------------------------------------------------
# Analizden ÖNCE elle seçim — preview_frame / analyze_with_roi
# ---------------------------------------------------------------------------

def _write_video(path, frames, fps):
    h, w = frames.shape[1:]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def test_preview_frame_is_the_size_the_analysis_will_use(tmp_path, heart_video):
    """Kullanıcı analiz başlamadan kalbi çizecek. Çizdiği bölgenin analizdeki kareyle birebir
    aynı boyutta olması şart; yoksa maske reddedilir."""
    from daphniavision.preprocessing import preprocess
    from daphniavision.heart.manual_roi import preview_frame
    path = _write_video(tmp_path / "kalp.avi", heart_video.frames, heart_video.fps)
    meta = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True)
    preview = preview_frame(path, meta)
    assert preview.dtype == np.uint8
    assert preview.shape[:2] == preprocess(path, meta).frames[0].shape


def test_preview_frame_is_in_colour(tmp_path, heart_video):
    """Önizleme RENKLİ olmalı: kullanıcı mikroskopta kalbi renginden seçiyor, griye çevrilince
    (gerçek bir videoda olduğu gibi) kalp görünmez oluyor ve doğru yeri çizemiyor."""
    from daphniavision.heart.manual_roi import preview_frame
    renkli = np.stack([heart_video.frames] * 3, axis=-1)
    renkli[..., 0] = np.clip(renkli[..., 0].astype(np.int32) + 60, 0, 255)   # kırmızıya çalan doku
    path = tmp_path / "renkli.avi"
    h, w = renkli.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), heart_video.fps, (w, h))
    for frame in renkli:
        writer.write(frame[..., ::-1])            # RGB -> BGR
    writer.release()
    meta = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True)
    preview = preview_frame(path, meta)
    assert preview.ndim == 3 and preview.shape[2] == 3
    assert int(preview[..., 0].mean()) > int(preview[..., 2].mean()) + 20   # renk korunmuş


def test_preview_frame_reads_only_a_few_frames(tmp_path, heart_video, monkeypatch):
    """Önizleme hızlı olmalı: videonun tamamı okunmaz."""
    from daphniavision.preprocessing import video_io
    from daphniavision.heart.manual_roi import preview_frame
    path = _write_video(tmp_path / "kalp.avi", heart_video.frames, heart_video.fps)
    seen = {}
    real = video_io.read_video

    def spy(*args, **kwargs):
        seen["max_frames"] = kwargs.get("max_frames")
        return real(*args, **kwargs)

    monkeypatch.setattr(video_io, "read_video", spy)
    preview_frame(path, ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True))
    assert seen["max_frames"] is not None
    assert seen["max_frames"] < len(heart_video.frames)


def test_roi_figure_accepts_a_colour_preview():
    from daphniavision.heart.manual_roi import roi_figure
    renkli = np.zeros((*SHAPE, 3), np.uint8)
    renkli[..., 0] = 200
    fig = roi_figure(renkli)
    image = next(t for t in fig.data if isinstance(t, go.Image))
    assert np.asarray(image.z).shape[:2] == SHAPE


def test_preview_frame_explains_a_missing_file(tmp_path):
    from daphniavision.heart.manual_roi import preview_frame
    with pytest.raises(FileNotFoundError, match="bulunamadı"):
        preview_frame(tmp_path / "yok.avi",
                      ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True))


def test_first_analysis_can_start_with_a_drawn_region(tmp_path, monkeypatch, heart_video):
    """Kullanıcı 'kalbi ben işaretleyeceğim' derse otomatik arama hiç yapılmaz."""
    from daphniavision.heart.manual_roi import analyze_with_roi
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "deneme.db", raising=False)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs", raising=False)
    monkeypatch.setattr(pipeline, "PREPROCESS_ENTRYPOINT", (__name__, "_temporary_preprocess"))
    path = _write_video(tmp_path / "kalp.avi", heart_video.frames, heart_video.fps)
    meta = ExperimentMeta(analysis_type=AnalysisType.HEART, substance="", is_control=True)
    result = analyze_with_roi(path, meta, heart_video.heart_mask, original_name="kalp.avi")

    assert result.heart is not None
    assert abs(result.heart.bpm - heart_video.bpm) <= 3
    assert result.heart.roi_source == "manual"
    art = pipeline.load_artifacts(result)
    assert np.array_equal(art["roi_mask"], heart_video.heart_mask)
    assert "heatmap" not in art                       # otomatik arama yapılmadı
