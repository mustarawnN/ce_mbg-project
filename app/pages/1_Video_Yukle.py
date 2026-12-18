"""Video yükleme sayfası.

Önce analiz türü seçilir: Yüzme (24 kuyucuklu plaka, 3 dk, 30 FPS) veya Kalp Atım Hızı (mikroskop, 20 s, 60 FPS).
Video yüklenir ve deney bilgisi formu doldurulur
(madde, doz, kontrol mü, sıcaklık, yaş/boy, sabitleme yöntemi, bekleme süresi, notlar).
Yüzme videosunda her kuyucuğun hangi gruba/doza ait olduğu plaka şeması üzerinden girilir.
Video kaydedilir ve analiz ilerleme çubuğuyla başlatılır.

Kalp analizinde kalp bölgesinin nasıl bulunacağı kullanıcıya sorulur: "Otomatik bul" (ısı haritası)
ya da "Kalbi ben işaretleyeceğim". İkincisinde analiz hemen başlamaz; önce videonun önizleme karesi
gösterilir, kullanıcı kalbi çizer ve analiz o bölgeyle çalışır (otomatik arama hiç yapılmaz).

Analiz bitince (veya hata verince) run_id st.session_state["current_run_id"] anahtarına yazılır;
sonuç sayfaları bu anahtarı okur.

Not: Analiz şimdilik sayfayla aynı süreçte (eşzamanlı) çalışır; sekme kapanırsa yarım kalır ve run 'calisiyor'
durumunda kalabilir. Uzun videolar için arka plan işine geçiş sonraki adımdır.

Sorumlu: Ali
"""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from daphniavision import config  # noqa: E402
from daphniavision.heart.manual_roi import (  # noqa: E402
    analyze_with_roi,
    preview_frame,
    roi_figure,
    selection_to_mask,
)
from daphniavision.pipeline import PipelineError, StageNotReadyError, run  # noqa: E402
from daphniavision.schemas import (  # noqa: E402
    PLATE_COLS,
    PLATE_ROWS,
    WELL_LABELS,
    AnalysisType,
    ExperimentMeta,
    WellAssignment,
)
from daphniavision.storage import db  # noqa: E402

SESSION_RUN_KEY = "current_run_id"
MANUAL_PENDING_KEY = "manual_roi_pending"   # çizim bekleyen video: {"video_path", "meta", "original_name"}
ROI_AUTO = "Otomatik bul (önerilen)"
ROI_MANUAL = "Kalbi ben işaretleyeceğim"
DRAW_HEIGHT_PX = 520
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv"]
RESULT_PAGES = {
    AnalysisType.SWIMMING: "pages/2_Yuzme_Sonucu.py",
    AnalysisType.HEART: "pages/3_Kalp_Sonucu.py",
}


def raw_dir() -> Path:
    return Path(getattr(config, "RAW_DIR", _ROOT / "data" / "raw"))


def save_upload(uploaded) -> Path:
    """Yüklenen dosyayı data/raw altına benzersiz adla, parça parça kopyalayarak yazar."""
    target_dir = raw_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded.name).name.replace(" ", "_")
    target = target_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    uploaded.seek(0)
    with target.open("wb") as f:
        shutil.copyfileobj(uploaded, f, length=16 * 1024 * 1024)
    return target


def empty_plate_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Kuyucuk": list(WELL_LABELS),
            "Grup": ["" for _ in WELL_LABELS],
            "Doz": [None for _ in WELL_LABELS],
            "Kontrol": [False for _ in WELL_LABELS],
            "Boş": [False for _ in WELL_LABELS],
        }
    )


def plate_df_from_rows(row_doses: dict[str, float | None]) -> pd.DataFrame:
    """Satır bazlı hızlı doldurma: her plaka satırı (A-D) tek bir doz alır; doz boşsa kontrol sayılır."""
    df = empty_plate_df()
    for i, label in enumerate(df["Kuyucuk"]):
        dose = row_doses.get(label[0])
        if dose is None:
            df.loc[i, ["Grup", "Kontrol"]] = ["Kontrol", True]
        else:
            df.loc[i, ["Grup", "Doz"]] = [f"{dose:g}", dose]
    return df


def plate_map_from_df(df: pd.DataFrame) -> dict[str, WellAssignment]:
    plate: dict[str, WellAssignment] = {}
    for _, row in df.iterrows():
        dose = row["Doz"]
        plate[str(row["Kuyucuk"])] = WellAssignment(
            group=str(row["Grup"] or "").strip(),
            dose=None if pd.isna(dose) else float(dose),
            is_control=bool(row["Kontrol"]),
            empty=bool(row["Boş"]),
        )
    return plate


def optional(value: float | None) -> float | None:
    """number_input'tan gelen değeri float'a çevirir; boş bırakılan alan (None) None kalır."""
    return None if value is None else float(value)


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Video Yükle · DaphniaVision", page_icon="📤", layout="wide")
db.init_db()

st.title("Video Yükle")


def progress_bar(baslik: str):
    """İlerleme çubuğunu kurar; (çubuk, ilerlemeyi bildiren fonksiyon) döndürür.

    Çubuk da döndürülür: analiz bitince çağıran taraf çubuğu "Tamamlandı"ya çeker.
    """
    bar = st.progress(0.0, text=baslik)

    def on_progress(fraction: float, stage: str) -> None:
        bar.progress(min(max(fraction, 0.0), 1.0), text=f"{stage} · %{fraction * 100:.0f}")

    return bar, on_progress


def draw_before_analysis(pending: dict) -> None:
    """Analiz başlamadan kullanıcı kalbi çizer; analiz ancak o bölgeyle başlar."""
    st.subheader("Kalbi işaretleyin")
    try:
        frame = preview_frame(pending["video_path"], pending["meta"])
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Önizleme açılamadı: {exc}")
        if st.button("Vazgeç ve forma dön"):
            st.session_state.pop(MANUAL_PENDING_KEY, None)
            st.rerun()
        return
    st.markdown(
        "Fareyle **kalbin çevresini çizin** (basılı tutup kalbin etrafında dolaşın). Sağ üstteki "
        "araçlardan dikdörtgen seçimini de kullanabilirsiniz. Yanlış çizerseniz yeniden çizin; "
        "son çizdiğiniz bölge kullanılır."
    )
    st.caption(
        "Görüntü renkli gösteriliyor (analiz gri kareyle yapılır; renk yalnız sizin seçebilmeniz için). "
        "Kalp, başın hemen arkasında, sırt tarafında duran küçük oval yapıdır. Bağırsak ve süzgeç "
        "bacakları da düzenli hareket eder; onları değil kalbi çizin."
    )
    fig = roi_figure(frame)
    fig.update_layout(height=DRAW_HEIGHT_PX)
    event = st.plotly_chart(
        fig, key="pre_draw", on_select="rerun", selection_mode=("lasso", "box"), width="stretch",
        config={"displaylogo": False, "scrollZoom": False},
    )
    mask = selection_to_mask(event.selection if event else None, frame.shape[:2])
    if mask is None:
        st.caption("Henüz bir bölge çizilmedi.")
    else:
        st.caption(f"Çizilen bölge: {int(mask.sum())} piksel.")

    c1, c2 = st.columns([1, 3])
    start = c1.button("Bu bölgeyle analiz et", type="primary", disabled=mask is None)
    if c2.button("Vazgeç ve forma dön"):
        st.session_state.pop(MANUAL_PENDING_KEY, None)
        st.rerun()
    if not start:
        return

    bar, on_progress = progress_bar("Analiz başlıyor...")
    try:
        result = analyze_with_roi(
            pending["video_path"], pending["meta"], mask,
            progress=on_progress,
            original_name=pending.get("original_name"),
        )
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Analiz başlatılamadı: {exc}")
        return
    except PipelineError as exc:
        st.session_state[SESSION_RUN_KEY] = exc.run_id
        st.session_state.pop(MANUAL_PENDING_KEY, None)
        st.error(f"Analiz başarısız oldu.\n\n{exc}\n\nRun: `{exc.run_id}`")
        return
    st.session_state[SESSION_RUN_KEY] = result.run_id
    st.session_state.pop(MANUAL_PENDING_KEY, None)
    bar.progress(1.0, text="Tamamlandı")
    st.success("Analiz tamamlandı.")
    st.page_link(RESULT_PAGES[AnalysisType.HEART], label="Sonucu aç", icon="🫀")
    st.stop()


_pending = st.session_state.get(MANUAL_PENDING_KEY)
if _pending:
    # Çizim bekleniyor: form gösterilmez, sayfa yalnızca çizim ekranıdır.
    draw_before_analysis(_pending)
    st.stop()

type_label = st.radio(
    "Analiz türü",
    ["Yüzme (24 kuyucuklu plaka)", "Kalp atım hızı (mikroskop)"],
    horizontal=True,
)
analysis_type = AnalysisType.SWIMMING if type_label.startswith("Yüzme") else AnalysisType.HEART

if analysis_type is AnalysisType.SWIMMING:
    st.caption("Çekim standardı: 1080p, 30 FPS, 3 dakika; plakanın tamamı kadrajda, kuyucuk başına bir canlı.")
else:
    st.caption("Çekim standardı: en az 30 FPS (tercihen 60), 20 saniye; otomatik pozlama/odak kapalı, kalp kadraj ortasında.")

uploaded = st.file_uploader("Video dosyası", type=VIDEO_TYPES)

# Plaka şeması (yalnızca yüzme) form dışında tutulur ki hızlı doldurma anında tabloya yansısın.
plate_df: pd.DataFrame | None = None
if analysis_type is AnalysisType.SWIMMING:
    st.subheader("Plaka şeması")
    with st.expander("Satır bazlı hızlı doldurma (her satır tek doz)"):
        cols = st.columns(len(PLATE_ROWS))
        row_doses: dict[str, float | None] = {}
        for col, row_letter in zip(cols, PLATE_ROWS):
            row_doses[row_letter] = col.number_input(
                f"{row_letter} satırı dozu (boş = kontrol)", min_value=0.0, value=None, format="%g",
                key=f"row_dose_{row_letter}",
            )
        if st.button("Tabloya uygula"):
            st.session_state["plate_df"] = plate_df_from_rows(row_doses)
    if "plate_df" not in st.session_state:
        st.session_state["plate_df"] = empty_plate_df()
    st.caption(f"{len(PLATE_ROWS)} satır × {PLATE_COLS} sütun. Canlı olmayan kuyucuklar için 'Boş' işaretleyin.")
    plate_df = st.data_editor(
        st.session_state["plate_df"],
        hide_index=True,
        width="stretch",
        disabled=["Kuyucuk"],
        column_config={
            "Doz": st.column_config.NumberColumn("Doz", min_value=0.0, format="%g"),
            "Kontrol": st.column_config.CheckboxColumn("Kontrol"),
            "Boş": st.column_config.CheckboxColumn("Boş"),
        },
        key="plate_editor",
    )

with st.form("experiment_form"):
    st.subheader("Deney bilgileri")
    c1, c2, c3 = st.columns(3)
    series_names = db.list_series()
    series_name = c1.text_input("Deney serisi", help=f"Mevcut seriler: {', '.join(series_names) or '—'}")
    substance = c2.text_input("Madde", placeholder="ör. kafein")
    dose_unit = c3.text_input("Doz birimi", value="mg/L")

    if analysis_type is AnalysisType.HEART:
        h1, h2 = st.columns(2)
        is_control = h1.checkbox("Kontrol grubu")
        dose = h2.number_input("Doz", min_value=0.0, value=None, format="%g")
        roi_choice = st.radio(
            "Kalp bölgesi nasıl bulunsun?",
            [ROI_AUTO, ROI_MANUAL],
            horizontal=True,
            help="Otomatik seçimde program kalbi ısı haritasıyla arar; bulamazsa yine size sorar. "
                 "Kalbin yerini biliyorsanız kendiniz işaretlemek daha güvenilirdir.",
        )
    else:
        is_control, dose = False, None
        roi_choice = ROI_AUTO

    c4, c5, c6, c7 = st.columns(4)
    temperature_c = c4.number_input("Sıcaklık (°C)", value=None, format="%g")
    age_days = c5.number_input("Yaş (gün)", min_value=0.0, value=None, format="%g")
    body_length_mm = c6.number_input("Boy (mm)", min_value=0.0, value=None, format="%g")
    wait_time_min = c7.number_input("Bekleme süresi (dk)", min_value=0.0, value=None, format="%g",
                                    help="Sabitleme sonrası çekime kadar geçen süre")
    fixation_method = st.text_input("Sabitleme yöntemi", placeholder="ör. metil selüloz")
    notes = st.text_area("Notlar")

    submitted = st.form_submit_button("Kaydet ve analizi başlat", type="primary")

if submitted:
    meta = ExperimentMeta(
        analysis_type=analysis_type,
        substance=substance.strip(),
        series_name=series_name.strip(),
        dose=optional(dose),
        dose_unit=dose_unit.strip() or "mg/L",
        is_control=bool(is_control),
        temperature_c=optional(temperature_c),
        age_days=optional(age_days),
        body_length_mm=optional(body_length_mm),
        fixation_method=fixation_method.strip(),
        wait_time_min=optional(wait_time_min),
        notes=notes.strip(),
        plate_map=plate_map_from_df(plate_df) if plate_df is not None else {},
    )

    problems = meta.validate()
    if uploaded is None:
        problems.insert(0, "Video dosyası seçilmedi.")
    if problems:
        st.error("Analiz başlatılamadı:\n\n" + "\n".join(f"- {p}" for p in problems))
        st.stop()

    with st.spinner("Video kaydediliyor..."):
        video_path = save_upload(uploaded)

    if analysis_type is AnalysisType.HEART and roi_choice == ROI_MANUAL:
        # Analiz hemen başlamaz: önce kullanıcı kalbi çizecek (sayfa başındaki çizim ekranı).
        st.session_state[MANUAL_PENDING_KEY] = {
            "video_path": str(video_path), "meta": meta, "original_name": uploaded.name,
        }
        st.rerun()

    bar, on_progress = progress_bar("Analiz başlıyor...")

    try:
        result = run(video_path, meta, progress=on_progress, original_name=uploaded.name)
    except StageNotReadyError as exc:
        st.session_state[SESSION_RUN_KEY] = exc.run_id
        st.warning(
            f"Video ve deney bilgileri kaydedildi, ancak analiz modülü henüz hazır değil.\n\n{exc}\n\n"
            f"Run: `{exc.run_id}` (Deney Geçmişi'nde 'hata' olarak görünür)."
        )
        st.stop()
    except PipelineError as exc:
        st.session_state[SESSION_RUN_KEY] = exc.run_id
        st.error(f"Analiz başarısız oldu.\n\n{exc}\n\nRun: `{exc.run_id}`")
        st.stop()

    st.session_state[SESSION_RUN_KEY] = result.run_id
    bar.progress(1.0, text="Tamamlandı")
    st.success(f"Analiz tamamlandı ({result.processing_time_s:.1f} s). Run: `{result.run_id}`")
    for w in result.warnings:
        st.warning(w.message)
    st.page_link(RESULT_PAGES[analysis_type], label="Sonucu aç", icon="➡️")
