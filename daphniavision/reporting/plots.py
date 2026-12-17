# PDF rapor için Matplotlib grafikleri.
# Isı haritası ve ROI, filtrelenmiş sinyal ve atımlar, güç spektrumu,
# atımlar arası süreler ve doz-yanıt eğrisi grafikleri.
# Sitedeki grafikler Plotly ile çizilir (etkileşimli); PDF'e gömmek için aynı grafiklerin
# Matplotlib karşılıkları burada üretilir.
# Sorumlu: Ali'nin dosyası; kalp ve doz-yanıt grafiklerini Vahit yazdı.

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from daphniavision import config
from daphniavision.schemas import GroupComparison

SIGNAL_COLOR = "#378ADD"
BEAT_COLOR = "#D85A30"
CONTROL_COLOR = "#8C8C8C"
DOSE_COLOR = "#378ADD"
CURVE_COLOR = "#D85A30"
FIGURE_SIZE = (7.0, 2.6)          # inç; A4 genişliğine (kenar boşluklarıyla) oturur
DPI = 150


def _figure(size=FIGURE_SIZE) -> Figure:
    figure = Figure(figsize=size, dpi=DPI)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.2)
    return figure


def signal_plot(timestamps: np.ndarray, signal: np.ndarray, beat_times: np.ndarray,
                max_seconds: float = 20.0) -> Figure:
    """Filtrelenmiş kalp sinyali ve bulunan atımlar. Uzun kayıtlarda ilk max_seconds saniye çizilir."""
    timestamps = np.asarray(timestamps, dtype=float)
    signal = np.asarray(signal, dtype=float)
    shown = timestamps <= (timestamps[0] + max_seconds) if len(timestamps) else slice(None)
    figure = _figure()
    axis = figure.add_subplot(111)
    axis.plot(timestamps[shown], signal[shown], color=SIGNAL_COLOR, linewidth=1.0)
    beats = np.asarray(beat_times, dtype=float)
    if len(beats):
        beats = beats[beats <= timestamps[shown][-1]] if np.any(shown) else beats
        axis.plot(beats, np.interp(beats, timestamps, signal), "o", color=BEAT_COLOR, markersize=4)
    axis.set_xlabel("Zaman (sn)")
    axis.set_ylabel("Sinyal")
    axis.set_yticks([])
    axis.grid(alpha=0.2)
    return figure


def spectrum_plot(freqs: np.ndarray, power: np.ndarray, bpm: float | None = None) -> Figure:
    """Güç spektrumu, BPM ekseninde; bulunan kalp hızı işaretlenir."""
    freqs = np.asarray(freqs, dtype=float)
    power = np.asarray(power, dtype=float)
    low, high = config.HEART_BAND_HZ
    band = (freqs >= low) & (freqs <= high)
    figure = _figure()
    axis = figure.add_subplot(111)
    axis.plot(freqs[band] * 60.0, power[band], color=SIGNAL_COLOR, linewidth=1.0)
    if bpm is not None and np.isfinite(bpm):
        axis.axvline(bpm, color=BEAT_COLOR, linestyle="--", linewidth=1.0)
        axis.annotate(f"{bpm:.1f} BPM", xy=(bpm, axis.get_ylim()[1]), xytext=(4, -10),
                      textcoords="offset points", color=BEAT_COLOR, fontsize=8)
    axis.set_xlabel("Kalp hızı (BPM)")
    axis.set_ylabel("Güç")
    axis.set_yticks([])
    axis.grid(alpha=0.2)
    return figure


def beats_plot(beat_times: np.ndarray) -> Figure | None:
    """Atımlar arası süreler (ritim düzensizliği). İki atımdan az varsa None."""
    beats = np.asarray(beat_times, dtype=float)
    if len(beats) < 2:
        return None
    intervals = np.diff(beats)
    figure = _figure()
    axis = figure.add_subplot(111)
    axis.plot(beats[1:], intervals, "o-", color=SIGNAL_COLOR, markersize=3, linewidth=1.0)
    axis.axhline(float(intervals.mean()), color=BEAT_COLOR, linestyle="--", linewidth=1.0)
    axis.set_xlabel("Zaman (sn)")
    axis.set_ylabel("Atım aralığı (sn)")
    axis.grid(alpha=0.2)
    return figure


def heatmap_plot(reference_frame: np.ndarray, heatmap: np.ndarray | None = None,
                 roi_mask: np.ndarray | None = None) -> Figure:
    """Videonun ortalama karesi; üstünde ısı haritası ve kalp bölgesinin kenarı."""
    figure = _figure(size=(4.0, 3.2))
    axis = figure.add_subplot(111)
    axis.imshow(reference_frame, cmap="gray")
    if heatmap is not None and np.asarray(heatmap).max() > 0:
        axis.imshow(heatmap, cmap="inferno", alpha=0.45)
    if roi_mask is not None and np.asarray(roi_mask).any():
        axis.contour(np.asarray(roi_mask, dtype=float), levels=[0.5], colors="white", linewidths=1.2)
    axis.set_axis_off()
    return figure


def group_plot(comparison: GroupComparison, metric_label: str = "Ortalama") -> Figure:
    """Grup ortalamaları çubuk grafiği, standart sapma çubuklarıyla."""
    groups = comparison.groups
    figure = _figure(size=(6.0, 3.0))
    axis = figure.add_subplot(111)
    axis.bar(
        [g.group for g in groups],
        [g.mean for g in groups],
        yerr=[g.sd for g in groups],
        capsize=4,
        color=[CONTROL_COLOR if g.is_control else DOSE_COLOR for g in groups],
    )
    axis.set_ylabel(metric_label)
    axis.tick_params(axis="x", labelrotation=20, labelsize=8)
    axis.grid(axis="y", alpha=0.2)
    figure.subplots_adjust(bottom=0.3)
    return figure


def dose_response_plot(comparison: GroupComparison, metric_label: str = "Ortalama") -> Figure | None:
    """Doz-yanıt eğrisi (log doz ekseni) ve EC50 çizgisi. Eğri yoksa None."""
    if comparison.curve_doses is None or comparison.curve_response is None:
        return None
    doses, means = [], []
    for group in comparison.groups:
        dose = 0.0 if group.is_control else group.dose
        if dose is None:
            continue
        doses.append(dose if dose > 0 else float(comparison.curve_doses[0]))
        means.append(group.mean)

    figure = _figure(size=(6.0, 3.0))
    axis = figure.add_subplot(111)
    axis.semilogx(comparison.curve_doses, comparison.curve_response, color=CURVE_COLOR, linewidth=1.5)
    axis.semilogx(doses, means, "o", color=DOSE_COLOR, markersize=5)
    if comparison.ec50 is not None and comparison.ec50 > 0:
        axis.axvline(comparison.ec50, color="#6A6A6A", linestyle="--", linewidth=1.0)
        axis.annotate(f"EC50 = {comparison.ec50:.3g}", xy=(comparison.ec50, axis.get_ylim()[1]),
                      xytext=(4, -10), textcoords="offset points", fontsize=8)
    axis.set_xlabel("Doz (log ölçek)")
    axis.set_ylabel(metric_label)
    axis.grid(alpha=0.2)
    return figure
