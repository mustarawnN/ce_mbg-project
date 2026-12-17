# Kalp bölgesinin (ROI) sonuç sayfasında elle çizilmesi.
# Kalp otomatik bulunamadığında veya yanlış yerde bulunduğunda kullanıcı görüntünün üstüne fareyle
# kement (serbest çizim) ya da dikdörtgen çizer; çizilen bölgeyle analiz yeniden çalıştırılır.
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
from daphniavision.schemas import AnalysisResult, Overrides, ProgressCallback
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

    Isı haritası ve mevcut kalp bölgesi (varsa) görüntünün üstüne çizilir. Plotly çizim olayını yalnız
    seçilebilir noktalar varken gönderdiği için görüntünün üstüne görünmez bir nokta ızgarası eklenir.
    """
    h, w = reference_frame.shape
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
