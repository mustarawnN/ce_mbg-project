"""Deney geçmişi sayfası.

Önceki analizler tablo halinde listelenir; seri, madde ve tarihe göre filtrelenir.
Seçilen sonuç tekrar açılabilir, tablo CSV olarak indirilebilir.

'Aç' işlemi run_id'yi st.session_state["current_run_id"] anahtarına yazar ve analiz türüne göre
Yüzme Sonucu veya Kalp Sonucu sayfasına geçer.

Sorumlu: Ali
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from daphniavision.schemas import AnalysisType, RunStatus  # noqa: E402
from daphniavision.storage import db  # noqa: E402

SESSION_RUN_KEY = "current_run_id"
RESULT_PAGES = {
    AnalysisType.SWIMMING.value: "pages/2_Yuzme_Sonucu.py",
    AnalysisType.HEART.value: "pages/3_Kalp_Sonucu.py",
}
TYPE_LABELS = {"Tümü": None, "Yüzme": AnalysisType.SWIMMING, "Kalp": AnalysisType.HEART}
STATUS_LABELS = {"Tümü": None, **{s.value: s for s in RunStatus}}
COLUMN_NAMES = {
    "started_at": "Tarih",
    "analysis_type": "Tür",
    "series": "Seri",
    "substance": "Madde",
    "dose": "Doz",
    "dose_unit": "Birim",
    "is_control": "Kontrol",
    "temperature_c": "Sıcaklık (°C)",
    "status": "Durum",
    "bpm": "BPM",
    "beat_count": "Atım",
    "reliability": "Güvenilirlik",
    "well_count": "Kuyucuk",
    "mean_speed_mm_s": "Ort. hız (mm/s)",
    "processing_time_s": "Süre (s)",
    "original_name": "Dosya",
    "error": "Hata",
    "run_id": "Run",
}

st.set_page_config(page_title="Deney Geçmişi · DaphniaVision", page_icon="🗂️", layout="wide")
db.init_db()

st.title("Deney Geçmişi")

with st.container(border=True):
    f1, f2, f3, f4 = st.columns(4)
    type_label = f1.selectbox("Analiz türü", list(TYPE_LABELS))
    series_options = ["Tümü", *db.list_series()]
    series_choice = f2.selectbox("Seri", series_options)
    substance = f3.text_input("Madde (içerir)")
    status_label = f4.selectbox("Durum", list(STATUS_LABELS))
    d1, d2 = st.columns(2)
    date_from = d1.date_input("Başlangıç tarihi", value=date.today() - timedelta(days=90))
    date_to = d2.date_input("Bitiş tarihi", value=date.today())

rows = db.list_history(
    analysis_type=TYPE_LABELS[type_label],
    series_name=None if series_choice == "Tümü" else series_choice,
    substance=substance.strip() or None,
    date_from=date_from.isoformat() if date_from else None,
    date_to=date_to.isoformat() if date_to else None,
    status=STATUS_LABELS[status_label],
)

if not rows:
    st.info("Bu filtrelerle eşleşen analiz bulunamadı.")
    st.page_link("pages/1_Video_Yukle.py", label="Yeni video yükle", icon="📤")
    st.stop()

df = pd.DataFrame(rows)
df["is_control"] = df["is_control"].astype(bool)
table = df[[c for c in COLUMN_NAMES if c in df.columns]].rename(columns=COLUMN_NAMES)

st.caption(f"{len(df)} analiz listeleniyor (en yeni üstte).")
st.dataframe(table, hide_index=True, use_container_width=True)

st.download_button(
    "Tabloyu CSV olarak indir",
    data=table.to_csv(index=False).encode("utf-8-sig"),  # utf-8-sig: Excel Türkçe karakterleri doğru açar
    file_name=f"deney_gecmisi_{date.today().isoformat()}.csv",
    mime="text/csv",
)

st.divider()
st.subheader("Sonucu aç")


def _label(run_id: str) -> str:
    r = df.loc[df["run_id"] == run_id].iloc[0]
    dose = "kontrol" if r["is_control"] else (f"{r['dose']:g} {r['dose_unit']}" if pd.notna(r["dose"]) else "—")
    return f"{r['started_at']} · {r['analysis_type']} · {r['substance'] or '—'} · {dose} · {r['status']}"


selected = st.selectbox("Analiz", df["run_id"].tolist(), format_func=_label)
selected_row = df.loc[df["run_id"] == selected].iloc[0]

if selected_row["status"] == RunStatus.FAILED.value:
    st.error(f"Bu analiz hata ile bitti: {selected_row['error'] or 'bilinmeyen hata'}")
elif selected_row["status"] in (RunStatus.PENDING.value, RunStatus.RUNNING.value):
    st.warning(f"Bu analiz henüz tamamlanmadı (aşama: {selected_row.get('stage') or '—'}).")

if st.button("Sonuç sayfasında aç", type="primary",
             disabled=selected_row["status"] != RunStatus.DONE.value):
    st.session_state[SESSION_RUN_KEY] = selected
    st.switch_page(RESULT_PAGES[selected_row["analysis_type"]])
