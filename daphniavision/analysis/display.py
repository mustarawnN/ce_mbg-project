# Grup karşılaştırması ve doz-yanıtın gösterimi: Karşılaştırma sayfası (app/pages/4_Karsilastirma.py)
# ve PDF rapor için grafik, tablo ve CSV üreten yardımcılar. Streamlit'e bağlı değildir; böylece
# test edilebilir ve rapor tarafında da kullanılabilir.
# Sorumlu: Vahit

from __future__ import annotations

import csv
import io

import numpy as np
import plotly.graph_objects as go

from daphniavision.schemas import GroupComparison

CONTROL_COLOR = "#8C8C8C"
DOSE_COLOR = "#378ADD"
CURVE_COLOR = "#D85A30"
EC50_COLOR = "#6A6A6A"


def tr(value: float | None, digits: int = 1) -> str:
    """Sayıyı Türkçe ondalık virgülle yazar; değer yoksa uzun çizgi."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def p_text(p_value: float | None) -> str:
    """p değerini okunur biçimde yazar (çok küçükse 'p < 0,001')."""
    if p_value is None or not np.isfinite(p_value):
        return "—"
    if p_value < 0.001:
        return "p < 0,001"
    return f"p = {tr(p_value, 3)}"


def group_figure(comparison: GroupComparison, metric_label: str = "Ortalama") -> go.Figure:
    """Grup ortalamaları çubuk grafiği; çubukların üstünde standart sapma."""
    groups = comparison.groups
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[g.group for g in groups],
        y=[g.mean for g in groups],
        error_y=dict(type="data", array=[g.sd for g in groups], visible=True),
        marker_color=[CONTROL_COLOR if g.is_control else DOSE_COLOR for g in groups],
        hovertemplate="%{x}<br>Ortalama: %{y:.1f}<extra></extra>",
    ))
    fig.update_layout(
        height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        yaxis=dict(title=metric_label),
        xaxis=dict(title=""),
    )
    return fig


def dose_response_figure(
    comparison: GroupComparison,
    metric_label: str = "Ortalama",
) -> go.Figure | None:
    """Doz-yanıt eğrisi (log doz ekseni), grup ortalamaları ve EC50 çizgisi. Eğri yoksa None."""
    if comparison.curve_doses is None or comparison.curve_response is None:
        return None
    doses, means = [], []
    for group in comparison.groups:
        dose = 0.0 if group.is_control else group.dose
        if dose is None:
            continue
        doses.append(dose if dose > 0 else float(comparison.curve_doses[0]))
        means.append(group.mean)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=comparison.curve_doses, y=comparison.curve_response, mode="lines", name="Model",
        line=dict(color=CURVE_COLOR, width=2), hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=doses, y=means, mode="markers", name="Grup ortalaması",
        marker=dict(color=DOSE_COLOR, size=9),
        hovertemplate="Doz: %{x:.3g}<br>Ortalama: %{y:.1f}<extra></extra>",
    ))
    if comparison.ec50 is not None and comparison.ec50 > 0:
        # EC50 çizgisi normal bir veri çizgisi olarak eklenir. add_vline log eksende şekli yanlış
        # yere koyuyor ve ekseni 10^32'ye kadar uzatıyordu (Plotly log eksende şekilleri log10
        # cinsinden bekliyor, çizerken veri cinsinden kullanıyor).
        low, high = float(np.min(comparison.curve_response)), float(np.max(comparison.curve_response))
        pad = 0.05 * (high - low or 1.0)
        fig.add_trace(go.Scatter(
            x=[comparison.ec50, comparison.ec50], y=[low - pad, high + pad], mode="lines",
            line=dict(color=EC50_COLOR, width=1, dash="dash"),
            hovertemplate=f"EC50 = {comparison.ec50:.3g}<extra></extra>", showlegend=False,
        ))
        fig.add_annotation(x=float(np.log10(comparison.ec50)), y=high + pad, yanchor="bottom",
                           text=f"EC50 = {comparison.ec50:.3g}", showarrow=False,
                           font=dict(color=EC50_COLOR, size=11))
    fig.update_layout(
        height=340, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
        xaxis=dict(title="Doz (log ölçek)", type="log"),
        yaxis=dict(title=metric_label),
    )
    return fig


def comparison_table(comparison: GroupComparison) -> list[dict[str, object]]:
    """Grup tablosu: sitede ve raporda gösterilecek, Türkçe biçimlenmiş satırlar."""
    rows: list[dict[str, object]] = []
    for group in comparison.groups:
        rows.append({
            "Grup": group.group,
            "Doz": "—" if group.dose is None else tr(group.dose, 0 if float(group.dose).is_integer() else 2),
            "n": group.n,
            "Ortalama": tr(group.mean),
            "SS": tr(group.sd, 2),
            "Kontrole göre": ("—" if group.pct_change_vs_control is None
                              else f"%{tr(group.pct_change_vs_control)}"),
            "Kontrolle fark": ("—" if group.is_control else p_text(group.p_vs_control)),
        })
    return rows


def summary_csv(comparison: GroupComparison) -> str:
    """Grup özetini CSV olarak verir (sayılar nokta ile: Excel ve analiz programları için)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["grup", "doz", "n", "ortalama", "standart_sapma",
                     "kontrole_gore_yuzde", "p_kontrolle"])
    for group in comparison.groups:
        writer.writerow([
            group.group,
            "" if group.dose is None else f"{group.dose:g}",
            group.n,
            f"{group.mean:.3f}",
            f"{group.sd:.3f}",
            "" if group.pct_change_vs_control is None else f"{group.pct_change_vs_control:.2f}",
            "" if group.p_vs_control is None else f"{group.p_vs_control:.4g}",
        ])
    return buffer.getvalue()
