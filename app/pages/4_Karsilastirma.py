# Karşılaştırma ve doz-yanıt sayfası.
# Kontrol ve doz grupları karşılaştırılır (şimdilik kalp hızı; yüzme metrikleri yüzme hattı bitince
# eklenecek), kontrole göre yüzde değişim ve istatistik testi gösterilir.
# Doz-yanıt eğrisi ve EC50 hesaplanır; koşulları farklı videolar için uyarı verilir.
# Seri raporu PDF olarak indirilir.
#
# Sayfada analiz kodu yoktur: hesaplar daphniavision/analysis/stats.py ve dose_response.py,
# grafikler ve tablo daphniavision/analysis/display.py içindedir.
# Sorumlu: Vahit

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from daphniavision.analysis.display import (  # noqa: E402
    comparison_table,
    dose_response_figure,
    group_figure,
    p_text,
    summary_csv,
    tr,
)
from daphniavision.analysis.stats import (  # noqa: E402
    condition_warnings,
    group_comparison,
    measurements_from_history,
)
from daphniavision.reporting.pdf_report import series_report  # noqa: E402
from daphniavision.schemas import AnalysisType, RunStatus, Severity  # noqa: E402
from daphniavision.storage import db  # noqa: E402

ALL_SERIES = "Tümü"
METRICS = {"Kalp hızı (BPM)": "bpm"}
MIN_RELIABILITY = 0.5           # güvenilirliği bunun altında kalan sonuçlar isteğe bağlı elenir
RELIABILITY_LABEL = "Güvenilirliği düşük sonuçları çıkar"

st.set_page_config(page_title="Karşılaştırma · DaphniaVision", page_icon="📊", layout="wide")
st.title("Karşılaştırma ve doz-yanıt")


def pick_rows():
    """Filtreleri gösterir ve seçilen analizlerin veritabanı satırlarını döndürür."""
    runs = db.list_history(analysis_type=AnalysisType.HEART, status=RunStatus.DONE)
    if not runs:
        st.info("Henüz tamamlanmış bir kalp analizi yok. Önce Video Yükle sayfasından video analiz edin.")
        st.stop()

    series = sorted({(row.get("series") or "").strip() for row in runs if (row.get("series") or "").strip()})
    columns = st.columns(3)
    with columns[0]:
        chosen = st.selectbox("Deney serisi", [ALL_SERIES] + series) if series else ALL_SERIES
    with columns[1]:
        metric_label = st.selectbox("Karşılaştırılan ölçüm", list(METRICS))
    with columns[2]:
        clean_only = st.checkbox(RELIABILITY_LABEL, value=True,
                                 help=f"Güvenilirliği {tr(MIN_RELIABILITY, 1)} altındaki sonuçlar "
                                      "(ör. ışık titremesi) karşılaştırmaya alınmaz.")

    if chosen != ALL_SERIES:
        runs = [row for row in runs if (row.get("series") or "").strip() == chosen]
    return runs, chosen, metric_label, METRICS[metric_label], clean_only


def show_warnings(comparison, rows):
    """Karşılaştırmanın ve koşul farklarının uyarılarını gösterir."""
    for warning in list(comparison.warnings) + condition_warnings(rows):
        if warning.severity is Severity.ERROR:
            st.error(warning.message)
        elif warning.severity is Severity.WARNING:
            st.warning(warning.message)
        else:
            st.info(warning.message)


rows, chosen_series, metric_label, metric, clean_only = pick_rows()
measurements = measurements_from_history(
    rows, metric=metric, min_reliability=MIN_RELIABILITY if clean_only else None
)
if not measurements:
    st.warning("Seçilen filtrelerde karşılaştırılacak sonuç kalmadı.")
    st.stop()

comparison = group_comparison(measurements, metric=metric, unit_of_observation="video")
st.caption(f"{len(measurements)} analiz, {len(comparison.groups)} grup.")
show_warnings(comparison, rows)

left, right = st.columns([3, 2])
with left:
    st.subheader("Gruplar")
    st.dataframe(comparison_table(comparison), width="stretch", hide_index=True)
    if comparison.p_value is not None:
        st.markdown(f"**Gruplar arası fark:** {comparison.test_name}, {p_text(comparison.p_value)}"
                    + ("  → gruplar arasında anlamlı fark var."
                       if comparison.p_value < 0.05 else "  → anlamlı fark bulunamadı."))
with right:
    st.subheader("Grup ortalamaları")
    st.plotly_chart(group_figure(comparison, metric_label), width="stretch",
                    config={"displaylogo": False})

curve = dose_response_figure(comparison, metric_label)
if curve is not None:
    st.subheader("Doz-yanıt eğrisi")
    chart, numbers = st.columns([3, 1])
    with chart:
        st.plotly_chart(curve, width="stretch", config={"displaylogo": False})
    with numbers:
        st.metric("EC50", "—" if comparison.ec50 is None else f"{comparison.ec50:.3g}")
        if comparison.ec50_ci:
            st.caption(f"%95 güven aralığı: {comparison.ec50_ci[0]:.3g} – {comparison.ec50_ci[1]:.3g}")
        st.caption("EC50: yanıtın yarıya indiği doz. Eğri, grup ortalamalarına oturtulan "
                   "4 parametreli lojistik (Hill) modelidir.")
else:
    st.caption("Doz-yanıt eğrisi için en az 4 farklı doz (kontrol dahil) gerekir.")

st.subheader("İndir")
downloads = st.columns(2)
with downloads[0]:
    st.download_button("Grup özetini CSV indir", summary_csv(comparison),
                       file_name="grup_ozeti.csv", mime="text/csv")
with downloads[1]:
    series_label = "" if chosen_series == ALL_SERIES else chosen_series
    st.download_button(
        "Seri raporunu PDF indir",
        series_report(comparison, series_name=series_label, metric_label=metric_label, rows=rows),
        file_name=f"{(series_label or 'seri').replace(' ', '_')}_raporu.pdf",
        mime="application/pdf",
    )
