# Kalp sonuçlarının gösterimi: sonuç sayfası (app/pages/3_Kalp_Sonucu.py) ve ileride PDF rapor için
# görüntü, grafik ve CSV üreten yardımcılar. Streamlit'e bağlı değildir; böylece test edilebilir ve
# rapor tarafında (reporting/) da kullanılabilir.
# Sorumlu: Mustafa

from __future__ import annotations

import io

import cv2
import numpy as np
import plotly.graph_objects as go

from daphniavision import config

SIGNAL_COLOR = "#378ADD"
BEAT_COLOR = "#D85A30"
HEATMAP_MAX_ALPHA = 0.6          # ısı haritasının en sıcak yerde görüntüyü örtme oranı
SIGNAL_FIRST_VIEW_S = 20.0       # sinyal grafiği ilk açıldığında gösterilen süre (gerisi kaydırılarak)


def overlay_image(
    reference_frame: np.ndarray,
    heatmap: np.ndarray | None = None,
    roi_mask: np.ndarray | None = None,
    width: int = 640,
) -> np.ndarray:
    """Gri kare üstüne ısı haritası (renkli, sıcak yerler daha opak) ve kalp bölgesinin kenarını çizer.

    Kareler küçültülmüş olabileceği için görüntü `width` piksel genişliğe büyütülür (en-boy oranı korunur).
    Döndürür: (yükseklik, width, 3) uint8 RGB görüntü.
    """
    h, w = reference_frame.shape
    size = (width, max(1, round(h * width / w)))
    gray = cv2.resize(reference_frame.astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)

    if heatmap is not None and heatmap.max() > 0:
        heat = cv2.resize(heatmap.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        heat = np.clip(heat / heatmap.max(), 0.0, 1.0)
        colors = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        colors = cv2.cvtColor(colors, cv2.COLOR_BGR2RGB).astype(np.float32)
        alpha = (HEATMAP_MAX_ALPHA * heat)[..., None]
        image = (1 - alpha) * image + alpha * colors

    image = np.clip(image, 0, 255).astype(np.uint8)
    if roi_mask is not None and roi_mask.any():
        mask = cv2.resize(roi_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(image, contours, -1, (255, 255, 255), thickness=2)
    return image


def signal_figure(timestamps: np.ndarray, signal: np.ndarray, beat_times: np.ndarray) -> go.Figure:
    """Filtrelenmiş kalp sinyali ve bulunan atımlar (noktalar). İlk görünüm ilk 20 sn; kaydırılabilir."""
    beat_y = np.interp(beat_times, timestamps, signal) if len(beat_times) else []
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=timestamps, y=signal, mode="lines", name="Kalp sinyali",
        line=dict(color=SIGNAL_COLOR, width=1.5), hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=beat_times, y=beat_y, mode="markers", name="Atım",
        marker=dict(color=BEAT_COLOR, size=7),
        hovertemplate="Atım: %{x:.2f} sn<extra></extra>",
    ))
    start = float(timestamps[0]) if len(timestamps) else 0.0
    fig.update_layout(
        height=260, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        xaxis=dict(title="Zaman (sn)", range=[start, start + SIGNAL_FIRST_VIEW_S],
                   rangeslider=dict(visible=True, thickness=0.08)),
        yaxis=dict(title="Sinyal", showticklabels=False),
    )
    return fig


def spectrum_figure(
    freqs: np.ndarray,
    power: np.ndarray,
    bpm: float,
    band_hz: tuple[float, float] = config.HEART_BAND_HZ,
) -> go.Figure:
    """Kalp bandındaki güç spektrumu, BPM ekseninde; bulunan kalp hızı kesik çizgiyle işaretli."""
    in_band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    x = freqs[in_band] * 60.0
    y = power[in_band] / (power[in_band].max() + 1e-12)
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines", line=dict(color=SIGNAL_COLOR, width=1.5),
        hovertemplate="%{x:.1f} BPM<extra></extra>",
    ))
    fig.add_vline(x=bpm, line=dict(color=BEAT_COLOR, dash="dash"))
    fig.add_annotation(x=bpm, y=1.0, text=f"{bpm:.1f} BPM".replace(".", ","), showarrow=False,
                       xanchor="left", xshift=6, yanchor="top")
    fig.update_layout(
        height=230, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        xaxis=dict(title="Kalp hızı (BPM)"),
        yaxis=dict(title="Göreli güç", range=[0, 1.05]),
    )
    return fig


def beats_csv(beat_times: np.ndarray) -> bytes:
    """Atım zamanları ve atımlar arası süreler; Excel'in Türkçe karakterleri doğru açması için utf-8-sig."""
    out = io.StringIO()
    out.write("atim_no,zaman_s,onceki_atimdan_s\n")
    previous = None
    for i, t in enumerate(np.asarray(beat_times, dtype=float), start=1):
        interval = "" if previous is None else f"{t - previous:.3f}"
        out.write(f"{i},{t:.3f},{interval}\n")
        previous = t
    return out.getvalue().encode("utf-8-sig")
