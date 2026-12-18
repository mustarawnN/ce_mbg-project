# Kalp analizi sonuç sayfası.
# BPM, atım sayısı, ritim düzensizliği ve güvenilirlik kartları gösterilir.
# Video üzerinde kalp ısı haritası ve ROI gösterilir; ROI elle düzeltilip yeniden analiz edilebilir.
# ROI seçiminin yanında kalbin yerini gösteren küçük bir referans görüntü bulunur (göz ile karışmaması için).
# Sinyal, spektrum ve atım aralıkları etkileşimli grafiklerle (Plotly) gösterilir.
#
# Hangi sonuç gösterilir: st.session_state["current_run_id"] (Video Yükle ve Deney Geçmişi sayfaları yazar).
# Yoksa veya kalp sonucu değilse son tamamlanan kalp analizlerinden biri seçtirilir.
# Sayısal sonuçlar veritabanından (db.load_result), diziler run klasöründen (pipeline.load_artifacts) okunur.
# Görüntü, grafik ve CSV daphniavision/heart/display.py'de üretilir.
# Elle kalp bölgesi: kalp bulunamazsa (veya kullanıcı düzeltmek isterse) görüntünün üstüne fareyle çizilir,
# çizilen bölgeyle yeniden analiz edilir (daphniavision/heart/manual_roi.py); yeni sonuç açılır.
# Sorumlu: Mustafa (sayfa), Vahit (elle kalp bölgesi)

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from daphniavision.analysis.bpm import bpm_from_beats  # noqa: E402
from daphniavision.heart.display import (  # noqa: E402
    beats_csv,
    overlay_image,
    signal_figure,
    spectrum_figure,
)
from daphniavision.heart.manual_roi import reanalyze_with_roi, roi_figure, selection_to_mask  # noqa: E402
from daphniavision.pipeline import PipelineError, load_artifacts  # noqa: E402
from daphniavision.reporting.pdf_report import heart_report  # noqa: E402
from daphniavision.schemas import AnalysisType, RunStatus, Severity  # noqa: E402
from daphniavision.storage import db  # noqa: E402

SESSION_RUN_KEY = "current_run_id"
SELECT_KEY = "heart_result_select"      # sonuç seçim kutusunun oturum anahtarı (yalnız bu sayfa)
METHOD_LABELS = {"mean_intensity": "Ortalama parlaklık", "optical_flow": "Optik akış"}
REANALYZE_LABEL = "Bu bölgeyle yeniden analiz et"
PDF_LABEL = "Bu analizin PDF raporunu indir"
DRAW_HEIGHT_PX = 520             # çizim alanının yüksekliği


def tr(value: float | None, digits: int = 1) -> str:
    """Sayıyı Türkçe ondalık virgülle yazar; değer yoksa uzun çizgi."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def pick_result():
    """Gösterilecek kalp sonucunu seçtirir ve yükler (hiç tamamlanmış kalp analizi yoksa sayfayı durdurur).

    Liste her zaman görünür; diğer sayfalardan gelen sonuç (session_state) listede seçili açılır.
    Kullanıcı listeden başka bir sonuç seçerse o gösterilir ve session_state'e yazılır.
    """
    current = st.session_state.get(SESSION_RUN_KEY)
    runs = db.list_history(analysis_type=AnalysisType.HEART, status=RunStatus.DONE)
    ids = [r["run_id"] for r in runs]

    # Diğer sayfadan gelen sonuç açılamıyorsa nedenini söyle (hata ile bitmiş veya henüz bitmemiş kalp analizi).
    if current and current not in ids:
        other = db.load_result(current)
        if other is not None and other.analysis_type is AnalysisType.HEART:
            if other.status is RunStatus.FAILED:
                st.error(f"Seçilen kalp analizi hata ile bitti: {other.error or 'bilinmeyen hata'}")
            else:
                st.warning("Seçilen kalp analizi henüz tamamlanmadı.")

    if not runs:
        st.info(
            "Henüz tamamlanmış bir kalp analizi yok. Soldaki menüden **Video Yükle** sayfasına gidip "
            "bir kalp videosu yükleyin ve analizi başlatın."
        )
        st.stop()

    # Seçim kutusu sabit bir anahtarla (SELECT_KEY) tutulur. Kutunun seçili değeri her çalışmada
    # parametreyle (index=) değiştirilseydi Streamlit onu yeni bir kutu sayar ve kullanıcının seçimini
    # atardı (tarayıcıda ikinci seçimin yok sayılması hatası). Kullanıcı seçince _remember ortak
    # anahtarı (SESSION_RUN_KEY) günceller; diğer sayfalardan gelen seçim de kutuya buradan yansır.
    by_id = {r["run_id"]: r for r in runs}
    if current in by_id:
        st.session_state[SELECT_KEY] = current
    elif st.session_state.get(SELECT_KEY) not in by_id:
        st.session_state[SELECT_KEY] = ids[0]

    def _remember() -> None:
        st.session_state[SESSION_RUN_KEY] = st.session_state[SELECT_KEY]

    chosen = st.selectbox(
        "Gösterilecek kalp analizi",
        ids,
        key=SELECT_KEY,
        on_change=_remember,
        format_func=lambda rid: f"{by_id[rid]['started_at']} · {by_id[rid]['original_name'] or '—'} · "
                                f"{by_id[rid]['substance'] or 'kontrol'}",
    )
    st.session_state[SESSION_RUN_KEY] = chosen
    return db.load_result(chosen)


def header(result, artifacts) -> None:
    video = db.get_video(result.video_id) or {}
    meta = result.meta
    if meta.is_control:
        group = "Kontrol grubu"
    else:
        dose = f"{meta.dose:g} {meta.dose_unit}" if meta.dose is not None else "doz yok"
        group = f"{meta.substance} · {dose}"
    parts = [video.get("original_name") or "", group]
    if meta.temperature_c is not None:
        parts.append(f"{tr(meta.temperature_c)} °C")
    t = artifacts.get("timestamps")
    if t is not None and len(t) > 1:
        frame_dt = float(np.median(np.diff(t)))
        parts.append(f"{tr(t[-1] - t[0] + frame_dt)} sn")
        parts.append(f"{1 / frame_dt:.0f} FPS")
    if result.processing_time_s is not None:
        parts.append(f"analiz {tr(result.processing_time_s)} sn")
    st.caption(" · ".join(p for p in parts if p))


def show_warnings(result) -> None:
    shown = {Severity.ERROR: st.error, Severity.WARNING: st.warning, Severity.INFO: st.info}
    for w in result.warnings:
        shown[w.severity](w.message)
    if result.heart is not None and not result.warnings:
        st.success("Sonuç güvenilir: iki ölçüm yöntemi uyuşuyor, uyarı yok.")


def heart_image(artifacts, key: str) -> None:
    frame = artifacts.get("reference_frame")
    if frame is None:
        st.caption("Bu analiz için görüntü kaydedilmemiş.")
        return
    heatmap, roi = artifacts.get("heatmap"), artifacts.get("roi_mask")
    c1, c2 = st.columns(2)
    show_heat = c1.checkbox("Isı haritası", value=heatmap is not None, disabled=heatmap is None, key=f"{key}_heat")
    show_roi = c2.checkbox("Kalp bölgesi", value=roi is not None, disabled=roi is None, key=f"{key}_roi")
    image = overlay_image(frame, heatmap if show_heat else None, roi if show_roi else None)
    st.image(image, width="stretch",
             caption="Sıcak (sarı-kırmızı) yerler kalp frekansında atan bölgeler; beyaz çizgi seçilen kalp bölgesi.")


def draw_heart_region(result, artifacts, key: str) -> None:
    """Kullanıcı kalbin çevresini çizer; düğmeyle aynı video çizilen bölgeyle yeniden analiz edilir."""
    frame = artifacts.get("reference_frame")
    if frame is None:
        st.caption("Bu analiz için görüntü kaydedilmemiş; kalp bölgesi çizilemez.")
        return
    st.markdown(
        "Fareyle **kalbin çevresini çizin** (basılı tutup kalbin etrafında dolaşın). Sağ üstteki "
        "araçlardan dikdörtgen seçimini de kullanabilirsiniz. Yanlış çizerseniz yeniden çizin; "
        "son çizdiğiniz bölge kullanılır."
    )
    fig = roi_figure(frame, artifacts.get("heatmap"), artifacts.get("roi_mask"))
    fig.update_layout(height=DRAW_HEIGHT_PX)
    event = st.plotly_chart(
        fig, key=f"{key}_draw", on_select="rerun", selection_mode=("lasso", "box"), width="stretch",
        config={"displaylogo": False, "scrollZoom": False},
    )
    mask = selection_to_mask(event.selection if event else None, frame.shape)
    if mask is None:
        st.caption("Henüz bir bölge çizilmedi.")
    else:
        st.caption(f"Çizilen bölge: {int(mask.sum())} piksel (görüntünün %{tr(100 * mask.mean())}'i).")
    if not st.button(REANALYZE_LABEL, key=f"{key}_go", type="primary", disabled=mask is None):
        return

    bar = st.progress(0.0, text="Yeniden analiz başlıyor...")

    def on_progress(fraction: float, stage: str) -> None:
        bar.progress(min(max(fraction, 0.0), 1.0), text=f"{stage} · %{fraction * 100:.0f}")

    try:
        new = reanalyze_with_roi(result, mask, progress=on_progress)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Yeniden analiz başlatılamadı: {exc}")
        return
    except PipelineError as exc:
        st.error(f"Yeniden analiz hata ile bitti: {exc}")
        return
    st.session_state[SESSION_RUN_KEY] = new.run_id
    st.rerun()


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Kalp Sonucu · DaphniaVision", page_icon="🫀", layout="wide")
db.init_db()
st.title("Kalp analizi sonucu")

result = pick_result()
artifacts = load_artifacts(result)
header(result, artifacts)
show_warnings(result)

h = result.heart
if h is None:
    # Kalp otomatik bulunamadı: sonuç yok, kullanıcıya videonun görüntüsü gösterilir.
    # Kullanıcı kalbi görüntünün üstüne çizer ve aynı video çizilen bölgeyle yeniden analiz edilir.
    st.subheader("Kalbi elle işaretleyin")
    draw_heart_region(result, artifacts, "noheart")
    st.stop()

beat_times = artifacts.get("beat_times", np.array([]))
bpm_peaks = bpm_from_beats(beat_times) if len(beat_times) >= 2 else None

# 1. Kartlar
m1, m2, m3, m4 = st.columns(4)
m1.metric("Kalp hızı (BPM)", tr(h.bpm), help="Frekans analizi (FFT) sonucu.")
m2.metric("Atım sayısı", str(h.beat_count))
m3.metric("Ritim düzensizliği", f"%{tr(h.ibi_cv * 100 if h.ibi_cv is not None else None)}",
          help="Atımlar arası sürelerin değişkenlik katsayısı (CV). Düzenli kalpte küçüktür.")
m4.metric("Güvenilirlik", tr(h.reliability, 2),
          help="0-1 arası. Düşükse sonucu videoyu izleyerek kontrol edin.")

# 2. Görüntü ve ayrıntılar
left, right = st.columns([1.15, 1])
with left:
    st.subheader("Kalp nerede bulundu")
    heart_image(artifacts, "heart")
    if st.checkbox("Kalp bölgesini elle düzelt", key="fix_roi",
                   help="Kalp yanlış yerde bulunduysa doğru bölgeyi çizip yeniden analiz edin."):
        draw_heart_region(result, artifacts, "fix")
with right:
    st.subheader("Ayrıntılar")
    rows = [
        ("Frekans analizi (FFT)", f"{tr(h.bpm)} BPM"),
        ("Atım sayımı", f"{tr(bpm_peaks)} BPM"),
        ("Ortalama atım aralığı", f"{tr(h.ibi_mean_s, 2)} sn"),
        ("Atım aralığı SD", f"{tr(h.ibi_sd_s * 1000 if h.ibi_sd_s is not None else None)} ms"),
        ("RMSSD", f"{tr(h.rmssd_s * 1000 if h.rmssd_s is not None else None)} ms"),
        ("Duraksama (kalp atlamış)", "—" if h.pause_count is None else str(h.pause_count)),
        ("Sayılamayan atım", str(h.missed_beat_count)),
        ("Sinyal yöntemi", METHOD_LABELS.get(h.method, h.method or "—")),
        ("Kalp bölgesi", "Otomatik (ısı haritası)" if "heatmap" in artifacts else "Elle çizildi"),
    ]
    st.markdown("| Ölçüm | Değer |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows))
    csv_col, pdf_col = st.columns(2)
    with csv_col:
        st.download_button(
            "Atım zamanlarını CSV indir",
            data=beats_csv(beat_times),
            file_name=f"kalp_atimlari_{result.run_id[:8]}.csv",
            mime="text/csv",
        )
    with pdf_col:
        st.download_button(
            PDF_LABEL,
            data=heart_report(result, artifacts,
                              original_name=(db.get_video(result.video_id) or {}).get("original_name", "")),
            file_name=f"kalp_raporu_{result.run_id[:8]}.pdf",
            mime="application/pdf",
        )

# 3. Grafikler
if "signal_clean" in artifacts:
    st.subheader("Kalp sinyali ve atımlar")
    st.plotly_chart(signal_figure(artifacts["timestamps"], artifacts["signal_clean"], beat_times))
    st.caption("Noktalar bulunan atımlar. Alttaki çubukla kaydırıp yakınlaştırabilirsiniz.")
if "spectrum_freqs" in artifacts:
    st.subheader("Frekans grafiği")
    st.plotly_chart(spectrum_figure(artifacts["spectrum_freqs"], artifacts["spectrum_power"], h.bpm))
    st.caption("Tek ve belirgin bir tepe güvenilir sonucu gösterir; birden çok tepe gürültülü videoya işaret eder.")
