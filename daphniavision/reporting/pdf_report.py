# PDF rapor üretimi (fpdf2).
# Tek video raporu (kalp): deney bilgileri, BPM, atım sayısı, ritim metrikleri, uyarılar ve grafikler.
# Tek video raporu (yüzme): plaka şeması, kuyucuk başına hız/mesafe/donma tablosu ve yörünge grafikleri
#   (yüzme hattı yazıldığında eklenecek).
# Deney serisi raporu: grup tablosu, yüzde değişim, istatistik testi, doz-yanıt ve EC50.
# Her rapora 'Yalnızca Araştırma ve Eğitim Amaçlıdır — Klinik Tanı İçin Kullanılamaz' uyarısı eklenir.
# Sorumlu: Ali'nin dosyası; kalp ve seri raporunu Vahit yazdı.
#
# Yazı tipi: Türkçe harfler (ı, ş, ğ, İ) için Unicode TTF gerekir; fpdf2'nin yerleşik yazı tipleri
# yalnız Latin-1 destekler. Matplotlib ile birlikte gelen DejaVuSans kullanılır, yani yeni bir
# kütüphane veya dosya eklenmez.

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
from fpdf import FPDF
from matplotlib.figure import Figure

from daphniavision.analysis.display import p_text, tr
from daphniavision.reporting import plots
from daphniavision.schemas import AnalysisResult, GroupComparison, Severity

DISCLAIMER = "Yalnızca Araştırma ve Eğitim Amaçlıdır — Klinik Tanı İçin Kullanılamaz."
TITLE = "DaphniaVision"
FONT_NAME = "DejaVu"
PAGE_WIDTH_MM = 190.0              # A4 (210 mm) - 2 x 10 mm kenar boşluğu
METHOD_LABELS = {"mean_intensity": "Ortalama parlaklık", "optical_flow": "Optik akış"}
ROI_LABELS = {"auto": "Otomatik bulundu", "manual": "Elle çizildi"}


def _font_path() -> Path:
    """Türkçe harfleri gösterebilen yazı tipi (matplotlib ile birlikte gelir)."""
    return Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


class Report(FPDF):
    """Başlığı, sayfa numarası ve zorunlu uyarısı olan rapor sayfası."""

    def __init__(self, subtitle: str = "") -> None:
        super().__init__(format="A4", unit="mm")
        self.subtitle = subtitle
        self.set_margins(10, 12, 10)
        self.set_auto_page_break(auto=True, margin=18)
        font = _font_path()
        self.add_font(FONT_NAME, "", str(font))
        self.add_font(FONT_NAME, "B", str(font))              # kalın yüz yoksa aynı dosya kullanılır
        self.set_font(FONT_NAME, size=10)

    def header(self) -> None:
        self.set_font(FONT_NAME, "B", 13)
        self.cell(0, 7, TITLE, new_x="LMARGIN", new_y="NEXT")
        if self.subtitle:
            self.set_font(FONT_NAME, size=9)
            self.set_text_color(90, 90, 90)
            self.cell(0, 5, self.subtitle, new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0, 0, 0)
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font(FONT_NAME, size=7)
        self.set_text_color(110, 110, 110)
        self.cell(0, 4, DISCLAIMER, align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 4, f"Sayfa {self.page_no()}", align="C")
        self.set_text_color(0, 0, 0)

    # -- yazım yardımcıları -------------------------------------------------

    def section(self, title: str) -> None:
        self.ln(2)
        self.set_font(FONT_NAME, "B", 11)
        self.cell(0, 6, title, new_x="LMARGIN", new_y="NEXT")
        self.set_font(FONT_NAME, size=10)

    def field_table(self, rows: Sequence[tuple[str, str]], label_width: float = 55.0) -> None:
        """İki sütunlu bilgi tablosu (etiket / değer)."""
        for label, value in rows:
            self.set_font(FONT_NAME, size=9)
            self.set_text_color(90, 90, 90)
            self.cell(label_width, 5.5, label)
            self.set_text_color(0, 0, 0)
            self.multi_cell(PAGE_WIDTH_MM - label_width, 5.5, str(value), new_x="LMARGIN", new_y="NEXT")

    def table(self, headers: Sequence[str], rows: Sequence[Sequence[str]],
              widths: Sequence[float] | None = None) -> None:
        """Basit tablo: başlık satırı gri, satırlar çizgili."""
        if widths is None:
            widths = [PAGE_WIDTH_MM / len(headers)] * len(headers)
        self.set_font(FONT_NAME, "B", 9)
        self.set_fill_color(235, 235, 235)
        for header, width in zip(headers, widths):
            self.cell(width, 6, header, border=1, fill=True, align="C")
        self.ln()
        self.set_font(FONT_NAME, size=9)
        for row in rows:
            for value, width in zip(row, widths):
                self.cell(width, 5.5, str(value), border=1, align="C")
            self.ln()

    def figure(self, figure: Figure | None, width: float = PAGE_WIDTH_MM) -> None:
        """Matplotlib grafiğini PNG olarak sayfaya yerleştirir (None ise hiçbir şey yapmaz)."""
        if figure is None:
            return
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", bbox_inches="tight")
        buffer.seek(0)
        self.image(buffer, w=width)
        self.ln(2)

    def warnings(self, items) -> None:
        """Analiz uyarılarını listeler."""
        if not items:
            return
        self.section("Uyarılar")
        marks = {Severity.ERROR: "HATA", Severity.WARNING: "UYARI", Severity.INFO: "BİLGİ"}
        self.set_font(FONT_NAME, size=9)
        for warning in items:
            self.multi_cell(0, 5, f"[{marks.get(warning.severity, 'BİLGİ')}] {warning.message}",
                            new_x="LMARGIN", new_y="NEXT")


def _meta_rows(result: AnalysisResult, original_name: str = "") -> list[tuple[str, str]]:
    meta = result.meta
    group = "Kontrol grubu" if meta.is_control else (
        f"{meta.substance} {tr(meta.dose, 2)} {meta.dose_unit}" if meta.dose is not None else meta.substance)
    rows = [
        ("Video", original_name or "—"),
        ("Deney serisi", meta.series_name or "—"),
        ("Grup", group or "—"),
        ("Sıcaklık", f"{tr(meta.temperature_c)} °C" if meta.temperature_c is not None else "—"),
        ("Yaş / boy", f"{tr(meta.age_days, 0)} gün / {tr(meta.body_length_mm, 1)} mm"),
        ("Sabitleme", meta.fixation_method or "—"),
        ("Bekleme süresi", f"{tr(meta.wait_time_min, 0)} dk" if meta.wait_time_min is not None else "—"),
        ("Analiz numarası", result.run_id),
    ]
    if meta.notes:
        rows.append(("Not", meta.notes))
    return rows


def heart_report(
    result: AnalysisResult,
    artifacts: dict[str, np.ndarray] | None = None,
    original_name: str = "",
) -> bytes:
    """Tek bir kalp analizinin PDF raporu.

    artifacts: pipeline.load_artifacts(result) çıktısı. Yoksa (eski analiz) rapor grafiksiz üretilir.
    Döndürür: PDF dosyasının içeriği (bytes).
    """
    artifacts = artifacts or {}
    pdf = Report(subtitle="Kalp analizi raporu")
    pdf.add_page()

    pdf.section("Deney bilgileri")
    pdf.field_table(_meta_rows(result, original_name))

    heart = result.heart
    if heart is None:
        pdf.section("Sonuç")
        pdf.multi_cell(0, 5.5, "Bu videoda kalp ölçülemedi. Aşağıdaki uyarılara bakın; kalbi sonuç "
                               "sayfasından elle işaretleyip yeniden analiz edebilirsiniz.",
                       new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.section("Kalp ölçümü")
        pdf.table(
            ["Kalp hızı (BPM)", "Atım sayısı", "Ritim düzensizliği", "Güvenilirlik"],
            [[tr(heart.bpm), str(heart.beat_count),
              "—" if heart.ibi_cv is None else f"%{tr(heart.ibi_cv * 100)}",
              tr(heart.reliability, 2)]],
        )
        pdf.ln(2)
        pdf.field_table([
            ("Frekans analizi (FFT)", f"{tr(heart.bpm_fft)} BPM"),
            ("Atım sayımı", f"{tr(heart.bpm_peaks)} BPM"),
            ("Ortalama atım aralığı", f"{tr(heart.ibi_mean_s, 2)} sn"),
            ("Atım aralığı SD", "—" if heart.ibi_sd_s is None else f"{tr(heart.ibi_sd_s * 1000, 1)} ms"),
            ("RMSSD", "—" if heart.rmssd_s is None else f"{tr(heart.rmssd_s * 1000, 1)} ms"),
            ("Duraklama (kalp atlamış)", "—" if heart.pause_count is None else str(heart.pause_count)),
            ("Sayılamayan atım", str(heart.missed_beat_count)),
            ("Kayıt süresi", f"{tr(heart.duration_s)} sn"),
            ("Yöntem", METHOD_LABELS.get(heart.method, heart.method or "—")),
            ("Kalp bölgesi", ROI_LABELS.get(heart.roi_source, heart.roi_source or "—")),
        ])

    if "reference_frame" in artifacts:
        pdf.section("Kalp nerede bulundu")
        pdf.figure(plots.heatmap_plot(artifacts["reference_frame"], artifacts.get("heatmap"),
                                      artifacts.get("roi_mask")), width=110)

    if {"timestamps", "signal_clean", "beat_times"} <= set(artifacts):
        pdf.section("Kalp sinyali ve atımlar")
        pdf.figure(plots.signal_plot(artifacts["timestamps"], artifacts["signal_clean"],
                                     artifacts["beat_times"]))
    if {"spectrum_freqs", "spectrum_power"} <= set(artifacts):
        pdf.section("Frekans grafiği")
        pdf.figure(plots.spectrum_plot(artifacts["spectrum_freqs"], artifacts["spectrum_power"],
                                       None if heart is None else heart.bpm))
    if "beat_times" in artifacts:
        beats = plots.beats_plot(artifacts["beat_times"])
        if beats is not None:
            pdf.section("Atımlar arası süreler")
            pdf.figure(beats)

    pdf.warnings(result.warnings)
    return bytes(pdf.output())


def series_report(
    comparison: GroupComparison,
    series_name: str = "",
    metric_label: str = "Kalp hızı (BPM)",
    rows: Sequence[dict[str, Any]] | None = None,
) -> bytes:
    """Bir deney serisinin PDF raporu: gruplar, istatistik testi, doz-yanıt ve EC50.

    rows: isteğe bağlı, seriye giren analizlerin db.list_history() satırları (video listesi için).
    """
    pdf = Report(subtitle=f"Deney serisi raporu{(' · ' + series_name) if series_name else ''}")
    pdf.add_page()

    pdf.section("Gruplar")
    pdf.table(
        ["Grup", "Doz", "n", "Ortalama", "SS", "Kontrole göre", "Kontrolle fark"],
        [[g.group,
          "—" if g.dose is None else f"{g.dose:g}",
          str(g.n),
          tr(g.mean),
          tr(g.sd, 2),
          "—" if g.pct_change_vs_control is None else f"%{tr(g.pct_change_vs_control)}",
          "—" if g.is_control else p_text(g.p_vs_control)] for g in comparison.groups],
        widths=[45, 20, 12, 25, 20, 30, 38],
    )
    pdf.ln(2)
    if comparison.p_value is not None:
        verdict = ("gruplar arasında anlamlı fark var" if comparison.p_value < 0.05
                   else "anlamlı fark bulunamadı")
        pdf.multi_cell(0, 5.5, f"Gruplar arası fark: {comparison.test_name}, "
                               f"{p_text(comparison.p_value)} → {verdict}.",
                       new_x="LMARGIN", new_y="NEXT")

    pdf.section("Grup ortalamaları")
    pdf.figure(plots.group_plot(comparison, metric_label), width=150)

    curve = plots.dose_response_plot(comparison, metric_label)
    if curve is not None:
        pdf.section("Doz-yanıt eğrisi")
        pdf.figure(curve, width=150)
        ec50 = "—" if comparison.ec50 is None else f"{comparison.ec50:.4g}"
        line = f"EC50: {ec50}"
        if comparison.ec50_ci:
            line += f"  (%95 güven aralığı: {comparison.ec50_ci[0]:.3g} – {comparison.ec50_ci[1]:.3g})"
        pdf.multi_cell(0, 5.5, line, new_x="LMARGIN", new_y="NEXT")

    if rows:
        pdf.section("Seriye giren videolar")
        pdf.table(
            ["Video", "Grup", "Doz", metric_label, "Güvenilirlik"],
            [[str(row.get("original_name") or "—"),
              "Kontrol" if row.get("is_control") else str(row.get("substance") or "—"),
              "—" if row.get("dose") is None else f"{float(row['dose']):g}",
              tr(row.get("bpm")),
              tr(row.get("reliability"), 2)] for row in rows],
            widths=[60, 40, 22, 38, 30],
        )

    pdf.warnings(comparison.warnings)
    return bytes(pdf.output())
