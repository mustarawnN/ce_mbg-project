# Kalp bölgesinin (ROI) elle çizilmesi.
# İki yerde kullanılır:
#  - Video Yükle sayfasında, analiz BAŞLAMADAN önce ("kalbi ben işaretleyeceğim" seçeneği):
#    preview_frame() ile analizdeki boyutta bir önizleme karesi alınır, kullanıcı kalbi çizer,
#    analyze_with_roi() o bölgeyle analizi başlatır. Otomatik arama hiç yapılmaz.
#  - Sonuç sayfasında, kalp bulunamadığında veya yanlış yerde bulunduğunda: reanalyze_with_roi().
# Kullanıcı görüntünün üstüne fareyle kement (serbest çizim) ya da dikdörtgen çizer.
#
# Çizim için yeni kütüphane yok: Plotly'nin seçim araçları kullanılır. Streamlit çizilen şekli
# {"lasso": [{"x": [...], "y": [...]}], "box": [{"x": [x0, x1], "y": [y0, y1]}]} biçiminde verir;
# koordinatlar görüntünün pikselleridir (x sütun, y satır). Görüntü analizdeki kare boyutunda
# gösterildiği için çizim doğrudan kalp hattının beklediği maskeye (Overrides.roi_mask) dönüşür.
#
# Yeniden analiz Ali'nin pipeline.run(..., video_id=..., overrides=...) yoluyla yapılır; yeni bir
# analiz kaydı açılır, eski sonuç silinmez. Streamlit'e bağlı değildir; böylece test edilebilir.
# Sorumlu: Vahit

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import plotly.graph_objects as go

from daphniavision import config, pipeline
from daphniavision.heart.display import overlay_image
from daphniavision.preprocessing import video_io
from daphniavision.schemas import AnalysisResult, ExperimentMeta, Overrides, ProgressCallback
from daphniavision.storage import db

GRID_POINTS_PER_SIDE = 40        # görünmez seçim ızgarası: uzun kenar boyunca nokta sayısı


def _shapes(selection: Mapping[str, Any] | None, key: str) -> list[Mapping[str, Any]]:
    if not selection:
        return []
    try:
        return list(selection.get(key) or [])
    except AttributeError:
        return []


def selection_to_mask(selection: Mapping[str, Any] | None, shape: tuple[int, int]) -> np.ndarray | None:
    """Plotly'de çizilen kement ve dikdörtgenleri (H, W) boyutunda dolu bir bool maskeye çevirir.

    Birden çok şekil çizilmişse birleştirilir; görüntü dışına taşan kısımlar kırpılır.
    Hiçbir şey çizilmemişse veya bölge config.HEART_MANUAL_ROI_MIN_PIXELS pikselden küçükse None döner.
    """
    h, w = shape
    canvas = np.zeros((h, w), np.uint8)
    for lasso in _shapes(selection, "lasso"):
        xs, ys = list(lasso.get("x") or []), list(lasso.get("y") or [])
        if len(xs) >= 3 and len(xs) == len(ys):
            pts = np.round(np.column_stack([xs, ys])).astype(np.int32)
            cv2.fillPoly(canvas, [pts], 1)
    for box in _shapes(selection, "box"):
        xs, ys = list(box.get("x") or []), list(box.get("y") or [])
        if len(xs) == 2 and len(ys) == 2:
            x0, x1 = sorted(int(round(v)) for v in xs)
            y0, y1 = sorted(int(round(v)) for v in ys)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, w - 1), min(y1, h - 1)
            if x0 <= x1 and y0 <= y1:
                canvas[y0:y1 + 1, x0:x1 + 1] = 1
    mask = canvas.astype(bool)
    if mask.sum() < config.HEART_MANUAL_ROI_MIN_PIXELS:
        return None
    return mask


def roi_figure(
    reference_frame: np.ndarray,
    heatmap: np.ndarray | None = None,
    roi_mask: np.ndarray | None = None,
) -> go.Figure:
    """Kalp bölgesini çizmek için görüntü: analizdeki kare boyutunda, kement aracıyla açılır.

    reference_frame gri (H, W) ya da renkli (H, W, 3) olabilir; renkli önizleme analiz öncesi
    çizimde kullanılır (kalp renkliyken çok daha seçilir).

    Isı haritası ve mevcut kalp bölgesi (varsa) görüntünün üstüne çizilir. Plotly çizim olayını yalnız
    seçilebilir noktalar varken gönderdiği için görüntünün üstüne görünmez bir nokta ızgarası eklenir.
    """
    h, w = reference_frame.shape[:2]
    if reference_frame.ndim == 3:
        rgb = np.ascontiguousarray(reference_frame, dtype=np.uint8)
    else:
        rgb = overlay_image(reference_frame, heatmap, roi_mask, width=w)
    step = max(1, max(h, w) // GRID_POINTS_PER_SIDE)
    gy, gx = np.mgrid[0:h:step, 0:w:step]

    fig = go.Figure()
    fig.add_trace(go.Image(z=rgb, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=gx.ravel(), y=gy.ravel(), mode="markers", marker=dict(opacity=0, size=4),
        hoverinfo="skip", showlegend=False,
    ))
    fig.update_xaxes(visible=False, range=[-0.5, w - 0.5])
    fig.update_yaxes(visible=False, range=[h - 0.5, -0.5], scaleanchor="x")
    fig.update_layout(
        dragmode="lasso", margin=dict(l=0, r=0, t=0, b=0), height=None,
        newselection=dict(line=dict(color="#00E0FF", width=2)),
    )
    return fig


def reanalyze_with_roi(
    result: AnalysisResult,
    roi_mask: np.ndarray,
    progress: ProgressCallback | None = None,
) -> AnalysisResult:
    """Aynı videoyu elle çizilen kalp bölgesiyle yeniden analiz eder; yeni sonucu döndürür.

    Maske, önceki analizin kare boyutunda olmalıdır (sonuç sayfasında gösterilen görüntü).
    Hatalar: maske boyutu yanlışsa ValueError, video dosyası artık yoksa FileNotFoundError;
    analiz sırasında bir hata olursa pipeline.PipelineError (yeni kayıt 'hata' olarak işaretlenir).
    """
    roi_mask = np.asarray(roi_mask, dtype=bool)
    frame = pipeline.load_artifacts(result).get("reference_frame")
    if frame is not None and roi_mask.shape != frame.shape:
        raise ValueError(
            f"Çizilen bölgenin boyutu {roi_mask.shape}, analiz edilen görüntünün boyutu {frame.shape}."
        )
    video = db.get_video(result.video_id)
    if video is None:
        raise FileNotFoundError("Bu analizin video kaydı bulunamadı.")
    path = Path(video["file_path"])
    if not path.exists():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {path}")
    return pipeline.run(
        path,
        result.meta,
        overrides=Overrides(roi_mask=roi_mask),
        progress=progress,
        original_name=video.get("original_name") or path.name,
        video_id=result.video_id,
    )


def preview_frame(
    video_path: str | Path,
    meta: ExperimentMeta,
    max_frames: int = config.HEART_PREVIEW_FRAMES,
) -> np.ndarray:
    """Analiz başlamadan kalbi çizmek için RENKLİ önizleme karesi (analizdeki kare boyutunda).

    Neden renkli: Analiz griye çevrilmiş karelerle yapılır, ama kullanıcı mikroskopta kalbi
    renginden ve dokusundan seçer. Gerçek bir deney videosunda gri karede kalp seçilemez hâle
    geldi ve kullanıcı doğru yeri çizemedi. Çizim renkli kare üstünde yapılır; maske yalnız
    konumdan ibarettir, analiz yine gri kareyle çalışır.

    İlk birkaç karenin ortalaması alınır: tek kare yerine ortalama gürültüyü azaltır.
    Boyut, ön işlemenin kullanacağı ölçekle aynıdır (gri okuyucudan alınır); böylece burada
    çizilen maske analizdeki kareye birebir oturur.

    Döndürür: (yükseklik, genişlik, 3) uint8 RGB.
    Hatalar: dosya yoksa veya kare okunamazsa FileNotFoundError.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {video_path}")
    settings = config.preprocessing_settings(meta.analysis_type)
    # Boyutu ön işlemenin kendi okuyucusundan alıyoruz: ölçek kuralı tek yerde kalsın.
    gray = video_io.read_video(video_path, scale=settings["scale"], max_frames=max_frames)
    if not len(gray.frames):
        raise FileNotFoundError(f"Videodan kare okunamadı: {video_path}")
    height, width = gray.frames[0].shape

    frames = _colour_frames(video_path, (width, height), max_frames)
    if not frames:
        return np.repeat(gray.frames.mean(axis=0).round().astype(np.uint8)[:, :, None], 3, axis=2)
    return np.stack(frames).mean(axis=0).round().astype(np.uint8)


def _colour_frames(video_path: Path, size: tuple[int, int], max_frames: int) -> list[np.ndarray]:
    """Videonun ilk karelerini RGB olarak, istenen boyutta okur (okunamazsa boş liste)."""
    capture = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while len(frames) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frames.append(frame[:, :, ::-1].astype(np.float32))      # BGR -> RGB
    finally:
        capture.release()
    return frames


def analyze_with_roi(
    video_path: str | Path,
    meta: ExperimentMeta,
    roi_mask: np.ndarray,
    progress: ProgressCallback | None = None,
    original_name: str | None = None,
) -> AnalysisResult:
    """Videoyu, kullanıcının çizdiği kalp bölgesiyle ilk kez analiz eder (otomatik arama yapılmaz).

    Maske preview_frame()'in verdiği kare boyutunda olmalıdır.
    Hatalar: dosya yoksa FileNotFoundError; analiz sırasında pipeline.PipelineError.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {video_path}")
    return pipeline.run(
        video_path,
        meta,
        overrides=Overrides(roi_mask=np.asarray(roi_mask, dtype=bool)),
        progress=progress,
        original_name=original_name or video_path.name,
    )
