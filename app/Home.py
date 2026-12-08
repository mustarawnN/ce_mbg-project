"""Streamlit web sitesinin ana (giriş) sayfası.

Platformun kısa tanıtımı ve iki analiz türü (Yüzme / Kalp Atım Hızı) için kullanım adımları gösterilir;
veritabanı burada başlatılır.
Çalıştırma: streamlit run app/Home.py

Sayfalar arası bağlam (diğer sayfalar da bu anahtarı kullanır):
  st.session_state["current_run_id"] : seçili/son analiz çalıştırmasının run_id'si.
  Sonuç sayfaları sonucu daphniavision.storage.db.load_result(run_id) ile yükler.

Sorumlu: Ali
"""

from __future__ import annotations

import sys
from pathlib import Path

# Geçici: paket kurulumu (pyproject.toml, pip install -e .) gelene kadar proje kökünü import yoluna ekler.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from daphniavision.storage import db  # noqa: E402

SESSION_RUN_KEY = "current_run_id"


@st.cache_resource
def _init_database() -> str:
    """Veritabanını uygulama süreci başına bir kez başlatır."""
    return str(db.init_db())


st.set_page_config(page_title="DaphniaVision", page_icon="🦐", layout="wide")

db_path = _init_database()

st.title("DaphniaVision")
st.markdown(
    "*Daphnia magna* videolarından **yüzme davranışını** ve **kalp atım hızını** otomatik ölçen, "
    "doz gruplarını kontrol grubuyla karşılaştırıp doz-yanıt eğrisi (EC50) çıkaran karar destek platformu."
)

col_swim, col_heart = st.columns(2)

with col_swim:
    st.subheader("🏊 Yüzme analizi")
    st.markdown(
        """
        **Video:** 24 kuyucuklu plaka, 1080p, 30 FPS, 3 dakika

        1. **Video Yükle** sayfasında analiz türü olarak *Yüzme*'yi seçin.
        2. Deney bilgilerini ve plaka şemasını (her kuyucuğun grubu/dozu) girin.
        3. Analizi başlatın; kuyucuklar bulunur, canlılar takip edilir.
        4. **Yüzme Sonucu** sayfasında hız, mesafe ve donma süresini inceleyin.
        """
    )

with col_heart:
    st.subheader("❤️ Kalp atım hızı analizi")
    st.markdown(
        """
        **Video:** mikroskop, en az 30 FPS (tercihen 60), 20 saniye

        1. **Video Yükle** sayfasında analiz türü olarak *Kalp*'i seçin.
        2. Madde, doz ve deney koşullarını girin.
        3. Analizi başlatın; kalp bölgesi bulunur, sinyal çıkarılır.
        4. **Kalp Sonucu** sayfasında BPM, atım sayısı ve ritmi inceleyin.
        """
    )

st.divider()
st.subheader("Sonrası")
st.markdown(
    "- **Karşılaştırma:** kontrol ve doz gruplarını karşılaştırın, EC50 hesaplayın, seri raporunu PDF olarak indirin.\n"
    "- **Deney Geçmişi:** önceki analizleri filtreleyin, yeniden açın, CSV olarak indirin."
)

c1, c2 = st.columns(2)
with c1:
    st.page_link("pages/1_Video_Yukle.py", label="Video yükle ve analiz başlat", icon="📤")
with c2:
    st.page_link("pages/5_Deney_Gecmisi.py", label="Deney geçmişi", icon="🗂️")

try:
    recent = db.list_history(limit=5)
except Exception as exc:  # veritabanı okunamazsa sayfa yine açılsın
    st.warning(f"Deney geçmişi okunamadı: {exc}")
    recent = []

if recent:
    st.subheader("Son analizler")
    st.dataframe(
        [
            {
                "Tarih": r["started_at"],
                "Tür": r["analysis_type"],
                "Madde": r["substance"],
                "Doz": r["dose"],
                "Durum": r["status"],
                "Dosya": r["original_name"],
            }
            for r in recent
        ],
        hide_index=True,
        use_container_width=True,
    )

st.caption(f"Veritabanı: `{db_path}`")
st.info("Yalnızca Araştırma ve Eğitim Amaçlıdır — Klinik Tanı İçin Kullanılamaz.", icon="ℹ️")
